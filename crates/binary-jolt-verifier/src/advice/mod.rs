//! The untrusted genesis region and the scoped contract for advised executions.

pub mod execution;
pub use execution::{AdvisedExecutionBinding, AdvisedExecutionError, CheckedAdvisedExecution};
pub mod reduction;

use reduction::{AdviceReductionError, AdviceReductionProof};

use crate::hash_suite::SUB_PROTOCOL_SUITE;
use crate::{
    admission::{
        descriptor::{DomainContext, DomainError, RegistrationDescriptor},
        Dimensions,
    },
    commitment::{BitsCommitmentScheme, BitsGeometry, BitsWire},
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    statement::{CheckedInputs, Statement, TraceExponent},
    transcript::{
        absorb, Identity, PaddedBytes, PayloadBuffer, PayloadError, ProgramMode, Session,
        SessionTranscript,
    },
    whir::{
        error::WhirError,
        params::{ParameterSet, Schedule, TraceContext, TraceOpening},
        wire::{WhirCommitment, WhirOpeningProof},
        WhirBits, WhirVerifierState,
    },
};
use binary_jolt_arith::{Configuration, LOG_ROW_WORDS};
use common::jolt_device::MemoryLayout;
use thiserror::Error;

const VERSION: u8 = 1;
const UNTRUSTED_ROLE: u8 = 2;
const PACKED_LE64: u8 = 1;
const RATE_ONE_EIGHTH: u8 = 3;
const MIN_LOG_WORDS: u8 = 5;
pub(crate) const MAX_LOG_WORDS: u8 = 22;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AdvicePolicy {
    #[default]
    Forbid,
    Require,
    Permit,
}

impl AdvicePolicy {
    pub(crate) fn check(self, present: bool) -> Result<(), AdviceError> {
        match (self, present) {
            (Self::Forbid, true) => Err(AdviceError::Forbidden),
            (Self::Require, false) => Err(AdviceError::Required),
            (Self::Forbid, false) | (Self::Require, true) | (Self::Permit, _) => Ok(()),
        }
    }
}

#[derive(Debug, Error)]
pub enum AdviceError {
    #[error("caller policy forbids untrusted advice")]
    Forbidden,
    #[error("caller policy requires untrusted advice")]
    Required,
    #[error("untrusted advice requires scoped committed-program admission")]
    Admission,
    #[error("untrusted advice trace parameter set {actual} differs from scoped set {expected}")]
    TraceParameterSet { expected: u16, actual: u8 },
    #[error("untrusted advice has invalid layout, length or geometry")]
    Region,
    #[error("invalid untrusted advice identity encoding")]
    Identity,
    #[error("untrusted advice differs from replayed initial RAM")]
    Replay,
    #[error("invalid untrusted advice proof encoding")]
    Encoding,
    #[error(transparent)]
    Transcript(#[from] PayloadError),
    #[error(transparent)]
    Opening(#[from] WhirError),
    #[error(transparent)]
    Reduction(#[from] AdviceReductionError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdviceRegion {
    start_word: u64,
    capacity_bytes: u64,
    byte_length: u64,
    log_words: u8,
}

impl AdviceRegion {
    pub fn new(layout: &MemoryLayout, byte_length: u64) -> Result<Self, AdviceError> {
        let capacity_bytes = layout.max_untrusted_advice_size;
        if byte_length == 0 || byte_length > capacity_bytes {
            return Err(AdviceError::Region);
        }
        let start_word = layout
            .remapped_word_address(layout.untrusted_advice_start)
            .map_err(|_| AdviceError::Region)?;
        let _ = Self::aligned_capacity_words(start_word, capacity_bytes)?;
        let log_words = byte_length
            .div_ceil(8)
            .checked_next_power_of_two()
            .ok_or(AdviceError::Region)?
            .ilog2()
            .max(u32::from(MIN_LOG_WORDS));
        let log_words = u8::try_from(log_words).map_err(|_| AdviceError::Region)?;
        if log_words > MAX_LOG_WORDS {
            return Err(AdviceError::Region);
        }
        Ok(Self {
            start_word,
            capacity_bytes,
            byte_length,
            log_words,
        })
    }

    pub(crate) fn aligned_capacity_words(
        start_word: u64,
        capacity_bytes: u64,
    ) -> Result<u64, AdviceError> {
        if capacity_bytes < 8 || !capacity_bytes.is_power_of_two() {
            return Err(AdviceError::Region);
        }
        let words = capacity_bytes / 8;
        if start_word & (words - 1) != 0 {
            return Err(AdviceError::Region);
        }
        Ok(words)
    }

    /// One aligned representative of each distinct reduction and opening schedule.
    #[cfg(feature = "test-utils")]
    pub fn opening_domain() -> impl Iterator<Item = Self> {
        (MIN_LOG_WORDS..=MAX_LOG_WORDS).map(|log_words| Self {
            start_word: 0,
            capacity_bytes: 8 << log_words,
            byte_length: 8 << log_words,
            log_words,
        })
    }

    #[cfg(feature = "test-utils")]
    pub fn identity_bytes(self) -> Result<usize, AdviceError> {
        Ok(self.metadata().len()
            + WhirCommitment::public_trace_encoded_length(self.geometry(), self.parameters()?)?)
    }

    pub fn start_word(self) -> u64 {
        self.start_word
    }

    pub fn capacity_bytes(self) -> u64 {
        self.capacity_bytes
    }

    pub fn byte_length(self) -> u64 {
        self.byte_length
    }

    pub fn log_words(self) -> u8 {
        self.log_words
    }

    pub fn geometry(self) -> BitsGeometry {
        BitsGeometry {
            log_rows: usize::from(self.log_words) - LOG_ROW_WORDS,
        }
    }

    pub fn parameters(self) -> Result<ParameterSet, AdviceError> {
        Ok(ParameterSet::new(RATE_ONE_EIGHTH)?)
    }

    /// The advice root's opening. Advice requires a committed program, and the
    /// genesis-advice opening runs after every other opening, so it is always
    /// terminal.
    pub const OPENING: TraceOpening = TraceOpening::Public;

    /// The advice root's WHIR schedule under [`Self::OPENING`].
    pub fn schedule(self) -> Result<Schedule, AdviceError> {
        Ok(
            TraceContext::for_opening(self.geometry(), self.parameters()?, Self::OPENING)?
                .into_schedule(),
        )
    }

    fn metadata(self) -> [u8; 29] {
        let mut bytes = [0; 29];
        let [version, role, encoding, set, log_words, range @ ..] = &mut bytes;
        *version = VERSION;
        *role = UNTRUSTED_ROLE;
        *encoding = PACKED_LE64;
        *set = RATE_ONE_EIGHTH;
        *log_words = self.log_words;
        for (dst, value) in range.as_chunks_mut::<8>().0.iter_mut().zip([
            self.start_word,
            self.capacity_bytes,
            self.byte_length,
        ]) {
            *dst = value.to_le_bytes();
        }
        bytes
    }

    pub fn commit_session<T: SessionTranscript>(self) -> Result<T, AdviceError> {
        let metadata = self.metadata();
        let mut instance = PayloadBuffer::new();
        instance.push(&PaddedBytes::new(&metadata, metadata.len() as u64)?);
        let identity = Identity::new(
            Configuration::RV64I,
            ProgramMode::Committed,
            RATE_ONE_EIGHTH,
        );
        Ok(T::from_session(&Session::advice_commit(identity, instance)))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CensusAdvice<'a> {
    pub(crate) n_max: u32,
    pub(crate) digest: &'a [u8; 32],
    pub(crate) identity: &'a AdviceIdentity,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdviceIdentity {
    region: AdviceRegion,
    commitment: WhirCommitment,
}

impl AdviceIdentity {
    pub fn new(region: AdviceRegion, commitment: WhirCommitment) -> Result<Self, AdviceError> {
        if commitment.parameters != region.parameters()?
            || commitment.samples.len() != region.schedule()?.commit_samples()
        {
            return Err(AdviceError::Identity);
        }
        Ok(Self { region, commitment })
    }

    pub fn region(&self) -> AdviceRegion {
        self.region
    }

    pub fn commitment(&self) -> &WhirCommitment {
        &self.commitment
    }

    pub(crate) fn check_region(&self, statement: &Statement) -> Result<(), AdviceError> {
        if self.region
            != AdviceRegion::new(&statement.device.memory_layout, self.region.byte_length)?
        {
            return Err(AdviceError::Region);
        }
        Ok(())
    }

    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        out.extend(self.region.metadata());
        self.commitment.write(out);
    }

    pub(crate) fn write_header(&self, out: &mut Vec<u8>) {
        out.extend(self.region.byte_length().to_le_bytes());
        self.commitment.write(out);
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn read_header<'a>(
        bytes: &'a [u8],
        layout: &MemoryLayout,
    ) -> Result<(AdviceRegion, &'a [u8], &'a [u8]), AdviceError> {
        Self::read_header_fields(bytes, layout, |_| AdviceError::Identity)
    }

    pub(crate) fn read_header_fields<'a, E: From<AdviceError>>(
        bytes: &'a [u8],
        layout: &MemoryLayout,
        truncated: impl Fn(usize) -> E,
    ) -> Result<(AdviceRegion, &'a [u8], &'a [u8]), E> {
        let (length, bytes) = bytes.split_first_chunk::<8>().ok_or_else(|| truncated(0))?;
        let region = AdviceRegion::new(layout, u64::from_le_bytes(*length))?;
        let parameters = region.parameters()?;
        let commitment_len =
            WhirCommitment::public_trace_encoded_length(region.geometry(), parameters)
                .map_err(AdviceError::from)?;
        let (commitment, rest) = bytes
            .split_at_checked(commitment_len)
            .ok_or_else(|| truncated(8))?;
        if !WhirCommitment::has_parameter_prefix(commitment, parameters) {
            return Err(AdviceError::Identity.into());
        }
        Ok((region, commitment, rest))
    }

    pub(crate) fn from_header(region: AdviceRegion, bytes: &[u8]) -> Result<Self, AdviceError> {
        let commitment =
            WhirCommitment::read_public_trace(bytes, region.geometry(), region.parameters()?)
                .ok_or(AdviceError::Identity)?;
        Ok(Self { region, commitment })
    }

    pub fn bind<T: SessionTranscript>(&self, transcript: &mut T) -> Result<(), AdviceError> {
        let mut bytes = Vec::new();
        self.write(&mut bytes);
        absorb(transcript, &PaddedBytes::new(&bytes, bytes.len() as u64)?);
        absorbed_root!(&self.commitment.root);
        Ok(())
    }

    pub(crate) fn verifier_state<T: SessionTranscript>(
        &self,
    ) -> Result<WhirVerifierState, AdviceError> {
        self.commit::<T>().map(|(_, state)| state)
    }

    pub(crate) fn commit<T: SessionTranscript>(
        &self,
    ) -> Result<(T, WhirVerifierState), AdviceError> {
        let mut transcript: T = self.region.commit_session()?;
        let state = WhirBits::verify_commit(
            &(),
            SUB_PROTOCOL_SUITE,
            self.region.geometry(),
            AdviceRegion::OPENING,
            &self.commitment,
            &mut transcript,
        )?;
        Ok((transcript, state))
    }
}

/// The identity is bound before execution challenges. The reduction and opening
/// authenticate the same source at the genesis RAM point.
#[derive(Clone, Debug)]
pub struct AdviceProof<O = WhirOpeningProof> {
    pub identity: AdviceIdentity,
    pub n_max: u32,
    pub execution_digest: [u8; 32],
    pub body: AdviceProofBody<O>,
}

/// Only genesis carries an advice reduction and opening. Imported words are
/// authenticated through the incoming full-RAM snapshot.
#[derive(Clone, Debug)]
pub enum AdviceProofBody<O = WhirOpeningProof> {
    Genesis {
        reduction: Box<AdviceReductionProof>,
        opening: O,
    },
    Imported,
}

impl<S: BitsCommitmentScheme> VerifierPreprocessing<S> {
    /// The scoped key requires advice for proving and verification.
    pub fn check_advice_profile(&self, present: bool) -> Result<(), AdviceError> {
        if self.requires_advice_envelope() {
            AdvicePolicy::Require.check(present)?;
        }
        Ok(())
    }
}

/// Checks public fixture scope before the advice wire selects any sizes.
pub fn check_context<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    log_T: TraceExponent,
) -> Result<(), AdviceError> {
    let row = scoped_row(preprocessing, statement)?;
    crate::proof::check_trace_exponent(log_T, Some(row)).map_err(|_| AdviceError::Admission)
}

pub(crate) fn scoped_row<'a, S: BitsCommitmentScheme>(
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &Statement,
) -> Result<&'a RegistrationDescriptor, AdviceError> {
    scoped_row_for_entry(preprocessing, statement).map_err(|_| AdviceError::Admission)
}

#[derive(Debug, Error)]
pub(crate) enum ScopeError {
    #[error(transparent)]
    Descriptor(#[from] DomainError),
    #[error(transparent)]
    Advice(#[from] AdviceError),
}

impl From<ScopeError> for BinaryJoltVerifierError {
    fn from(error: ScopeError) -> Self {
        match error {
            ScopeError::Descriptor(error) => error.into(),
            ScopeError::Advice(error) => error.into(),
        }
    }
}

pub(crate) fn scoped_row_for_entry<'a, S: BitsCommitmentScheme>(
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &Statement,
) -> Result<&'a RegistrationDescriptor, ScopeError> {
    let metadata = preprocessing.program().metadata();
    let configuration = metadata.profile.configuration();
    let admission = preprocessing.admission();
    let scoped = admission.advice_row(configuration, statement.continuation.is_some());
    let Some(row) = scoped.filter(|row| {
        preprocessing.key().is_some() && preprocessing.descriptor_digest() == Some(row.digest())
    }) else {
        let _ = preprocessing.integer_registration()?;
        return Err(AdviceError::Admission.into());
    };
    row.validate_metadata::<S>(metadata, preprocessing.program().mode())?;
    row.validate_statement_caps(statement, None, None)
        .map_err(|_| AdviceError::Admission)?;
    Ok(row)
}

#[cfg(all(test, feature = "test-utils"))]
pub(crate) fn check_trace_context<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    parameter_set: u8,
) -> Result<(), AdviceError> {
    let row = scoped_row(checked.preprocessing(), checked.statement())?;
    check_trace_context_with_registration(checked, parameter_set, row)
}

/// Checks the actual main trace parameters against the admitted row.
pub(crate) fn check_trace_context_with_registration<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    parameter_set: u8,
    row: &RegistrationDescriptor,
) -> Result<(), AdviceError> {
    let preprocessing = checked.preprocessing();
    let metadata = preprocessing.program().metadata();
    if u16::from(parameter_set) != row.fields().parameter_set {
        return Err(AdviceError::TraceParameterSet {
            expected: row.fields().parameter_set,
            actual: parameter_set,
        });
    }
    let dimensions = Dimensions {
        trace_bits: u8::try_from(checked.log_T()).map_err(|_| AdviceError::Admission)?,
        ram_bits: u8::try_from(checked.log_K_ram()).map_err(|_| AdviceError::Admission)?,
        bytecode_bits: u8::try_from(checked.log_K_bytecode())
            .map_err(|_| AdviceError::Admission)?,
    };
    row.validate_context::<S>(&DomainContext {
        dimensions,
        mode: preprocessing.program().mode(),
        role: checked.role(),
        parameter_set: u16::from(parameter_set),
        metadata,
    })
    .map_err(|_| AdviceError::Admission)
}

// keep: (c) advice alignment agrees with division at every valid capacity and at its edges
#[test]
fn advice_alignment_matches_remainder() {
    let capacities = [0, 1, 7, 9, 12, u64::MAX]
        .into_iter()
        .chain((3..64).map(|bits| 1_u64 << bits));
    for capacity in capacities {
        let words = capacity / 8;
        for start in [
            0,
            1,
            words.saturating_sub(1),
            words,
            words + 1,
            (2 * words).saturating_sub(1),
            2 * words,
            u64::MAX,
        ] {
            let expected =
                capacity >= 8 && capacity.is_power_of_two() && start.checked_rem(words) == Some(0);
            match AdviceRegion::aligned_capacity_words(start, capacity) {
                Ok(aligned) => {
                    assert!(expected);
                    assert_eq!(aligned, words);
                }
                Err(error) => {
                    assert!(matches!(error, AdviceError::Region), "{error}");
                    assert!(!expected);
                }
            }
        }
    }
}

#[cfg(feature = "test-utils")]
pub(crate) const MAX_TRACE_BITS: u8 = 24;
#[cfg(feature = "test-utils")]
pub(crate) const MAX_RAM_BITS: u8 = 26;
