//! Checked common statement and absorb-only binding for advised executions.

use super::{scoped_row_for_entry, AdviceError, AdviceIdentity, ScopeError};
use crate::hash_suite::HashSuite;
use crate::{
    admission::{
        descriptor::{DescriptorDigest, DomainContext, DomainError, RegistrationDescriptor},
        Dimensions,
    },
    commitment::BitsCommitmentScheme,
    join::{chunk_index_in_horizon, ExecutionStatement},
    statement::{CheckedInputs, Statement, TraceExponent},
    transcript::{
        absorb, memory_layout_words, Digest256, PaddedBytes, PayloadBuffer, PayloadError,
        ProtocolTag, SessionTranscript, Word,
    },
    whir::params::ParameterSet,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AdvisedExecutionError {
    #[error("advised execution has an invalid chunk cap")]
    Cap,
    #[error("advised execution requires a genesis statement without a continuation")]
    Genesis,
    #[error("advised execution differs from the checked key or common statement")]
    Context,
    #[error("advised execution has no admitted continuation profile")]
    ContinuationAdmission,
    #[error("advised chunk differs from the common execution binding")]
    Binding,
    #[error(transparent)]
    Descriptor(#[from] DomainError),
    #[error(transparent)]
    Advice(#[from] AdviceError),
    #[error(transparent)]
    Payload(#[from] PayloadError),
}

/// Repeated public header fields, checked together before any transcript effect.
#[derive(Clone, Copy)]
pub struct AdvisedExecutionBinding<'a> {
    pub n_max: u32,
    pub digest: &'a [u8; 32],
    pub identity: &'a AdviceIdentity,
}

/// An immutable common statement. The caller selects the admitted descriptor;
/// this type checks its agreement with the checked key, dimensions and trace set.
/// Chunk-local RAM sizes, endpoints and family populations remain in the preamble.
#[derive(Clone)]
pub struct CheckedAdvisedExecution {
    execution: ExecutionStatement,
    log_T: TraceExponent,
    row: RegistrationDescriptor,
    key_digest: [u8; 32],
    parameter_set: u8,
    continuations: bool,
    identity: AdviceIdentity,
    canonical: Vec<u8>,
    digest: [u8; 32],
}

impl CheckedAdvisedExecution {
    /// Constructs a present Single context. The caller's positive cap is bound
    /// even when it exceeds one; standalone Single callers normally pass one.
    pub fn single<S: BitsCommitmentScheme>(
        genesis: &CheckedInputs<'_, S>,
        n_max: u32,
        parameter_set: u8,
        identity: AdviceIdentity,
    ) -> Result<Self, AdvisedExecutionError> {
        let row = Self::scoped_row(genesis)?;
        Self::new(genesis, row, n_max, parameter_set, identity, false)
    }

    /// Constructs a multi-chunk context under the preprocessing's installed
    /// continuation profile, including its cap and admitted RAM dimensions.
    pub fn continuation<S: BitsCommitmentScheme>(
        genesis: &CheckedInputs<'_, S>,
        row: &RegistrationDescriptor,
        n_max: u32,
        parameter_set: u8,
        identity: AdviceIdentity,
    ) -> Result<Self, AdvisedExecutionError> {
        let mut expected = Self::scoped_row(genesis)?.clone();
        if expected.digest() != row.digest() {
            return Err(AdvisedExecutionError::Context);
        }
        let preprocessing = genesis.preprocessing();
        expected
            .select_profile(
                preprocessing.admission(),
                preprocessing.program().mode(),
                genesis.trace_exponent().get(),
            )
            .map_err(|_| AdvisedExecutionError::ContinuationAdmission)?;
        Self::continuation_with_registration(genesis, &expected, n_max, parameter_set, identity)
    }

    pub(crate) fn continuation_with_registration<S: BitsCommitmentScheme>(
        genesis: &CheckedInputs<'_, S>,
        row: &RegistrationDescriptor,
        n_max: u32,
        parameter_set: u8,
        identity: AdviceIdentity,
    ) -> Result<Self, AdvisedExecutionError> {
        if n_max < 2 {
            return Err(AdvisedExecutionError::Cap);
        }
        genesis
            .preprocessing()
            .admit_continuation_with_registration(
                genesis.trace_exponent().get(),
                u8::try_from(genesis.log_K_ram()).map_err(|_| AdvisedExecutionError::Context)?,
                n_max,
                Some(row),
            )
            .map_err(|_| AdvisedExecutionError::ContinuationAdmission)?;
        row.check_admitted_continuation_advice_scope(n_max)?;
        Self::new(genesis, row, n_max, parameter_set, identity, true)
    }

    pub(crate) fn new<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        row: &RegistrationDescriptor,
        n_max: u32,
        parameter_set: u8,
        identity: AdviceIdentity,
        continuations: bool,
    ) -> Result<Self, AdvisedExecutionError> {
        if !chunk_index_in_horizon(0, n_max) {
            return Err(AdvisedExecutionError::Cap);
        }
        let genesis = checked.statement();
        if genesis.continuation.is_some() {
            return Err(AdvisedExecutionError::Genesis);
        }
        row.validate_statement_caps(genesis, Some(identity.region().byte_length()), Some(n_max))?;
        Self::check_context(checked, row, parameter_set)?;
        identity.check_region(genesis)?;
        let program = checked.preprocessing().program();
        let mut identity_wire = Vec::new();
        identity.write(&mut identity_wire);
        let canonical = common_payload(
            genesis,
            (checked.entry_pc(), checked.trace_exponent()),
            row,
            program.binding_digest(),
            n_max,
            parameter_set,
            &identity_wire,
        )?;
        let digest = row.hash_suite().digest(&canonical);
        Ok(Self {
            execution: ExecutionStatement {
                statement: genesis.clone(),
                n_max,
            },
            log_T: checked.trace_exponent(),
            row: row.clone(),
            key_digest: *program.binding_digest(),
            parameter_set,
            continuations,
            identity,
            canonical,
            digest,
        })
    }

    fn check_context<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        row: &RegistrationDescriptor,
        parameter_set: u8,
    ) -> Result<(), AdvisedExecutionError> {
        let preprocessing = checked.preprocessing();
        let digest = row.digest();
        if preprocessing
            .key()
            .is_some_and(|key| key.descriptor_digest() != digest)
        {
            return Err(AdvisedExecutionError::Context);
        }
        if row.hash_suite() != preprocessing.hash_suite() {
            return Err(AdvisedExecutionError::Context);
        }
        if !checked.statement().device.trusted_advice.is_empty()
            || !checked.statement().device.untrusted_advice.is_empty()
        {
            return Err(AdvisedExecutionError::Context);
        }
        let _set = ParameterSet::trace(parameter_set)
            .map_err(|_| PayloadError::ParameterSet(parameter_set))?;
        row.validate_context::<S>(&DomainContext {
            dimensions: Dimensions {
                trace_bits: checked.trace_exponent().get(),
                ram_bits: u8::try_from(checked.log_K_ram())
                    .map_err(|_| AdvisedExecutionError::Context)?,
                bytecode_bits: u8::try_from(checked.log_K_bytecode())
                    .map_err(|_| AdvisedExecutionError::Context)?,
            },
            mode: preprocessing.program().mode(),
            role: checked.role(),
            parameter_set: u16::from(parameter_set),
            metadata: preprocessing.program().metadata(),
        })?;
        Ok(())
    }

    /// The trusted scoped row; a row saved on the checked inputs must equal it.
    fn scoped_row<'a, S: BitsCommitmentScheme>(
        checked: &'a CheckedInputs<'_, S>,
    ) -> Result<&'a RegistrationDescriptor, AdvisedExecutionError> {
        let row = scoped_row_for_entry(checked.preprocessing(), checked.statement()).map_err(
            |error| match error {
                ScopeError::Descriptor(error) => AdvisedExecutionError::Descriptor(error),
                ScopeError::Advice(error) => AdvisedExecutionError::Advice(error),
            },
        )?;
        if checked
            .admitted_registration()
            .is_some_and(|saved| saved.digest() != row.digest())
        {
            return Err(AdvisedExecutionError::Context);
        }
        Ok(row)
    }

    pub(crate) fn registration(&self) -> &RegistrationDescriptor {
        &self.row
    }

    pub fn descriptor_digest(&self) -> DescriptorDigest {
        self.row.digest()
    }

    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    /// The suite of the registration this execution runs under.
    pub fn hash_suite(&self) -> HashSuite {
        self.row.hash_suite()
    }

    /// Exact hash preimage, shared by producer and both verification APIs.
    pub fn canonical_bytes(&self) -> &[u8] {
        &self.canonical
    }

    pub fn identity(&self) -> &AdviceIdentity {
        &self.identity
    }

    pub fn execution(&self) -> &ExecutionStatement {
        &self.execution
    }

    pub fn n_max(&self) -> u32 {
        self.execution.n_max
    }

    pub fn binding(&self) -> AdvisedExecutionBinding<'_> {
        AdvisedExecutionBinding {
            n_max: self.execution.n_max,
            digest: &self.digest,
            identity: &self.identity,
        }
    }

    /// Checks the repeated header during the bounded package scan.
    pub fn check_binding(
        &self,
        binding: AdvisedExecutionBinding<'_>,
    ) -> Result<(), AdvisedExecutionError> {
        if binding.n_max != self.execution.n_max
            || binding.digest != &self.digest
            || binding.identity != &self.identity
        {
            return Err(AdvisedExecutionError::Binding);
        }
        Ok(())
    }

    /// Call immediately after `commit_preamble`, before trace commitment
    /// verification. Every check completes before the first absorb; no challenge
    /// or independent advice commitment session is executed here.
    pub fn bind_chunk<S: BitsCommitmentScheme, T: SessionTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        parameter_set: u8,
        binding: AdvisedExecutionBinding<'_>,
        transcript: &mut T,
    ) -> Result<(), AdvisedExecutionError> {
        let row = Self::scoped_row(checked)?;
        self.bind_chunk_with_registration(checked, parameter_set, binding, transcript, row)
    }

    pub(crate) fn bind_chunk_with_registration<S: BitsCommitmentScheme, T: SessionTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        parameter_set: u8,
        binding: AdvisedExecutionBinding<'_>,
        transcript: &mut T,
        row: &RegistrationDescriptor,
    ) -> Result<(), AdvisedExecutionError> {
        self.check_chunk_with_registration(checked, parameter_set, binding, row)?;
        absorb(transcript, &Digest256(self.digest));
        self.identity.bind(transcript)?;
        Ok(())
    }

    /// Checks the common context and local role without changing a transcript.
    /// Decoders call this before allocating native or integer proof bodies.
    pub fn check_chunk<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        parameter_set: u8,
        binding: AdvisedExecutionBinding<'_>,
    ) -> Result<(), AdvisedExecutionError> {
        let row = Self::scoped_row(checked)?;
        self.check_chunk_with_registration(checked, parameter_set, binding, row)
    }

    pub(crate) fn check_chunk_with_registration<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        parameter_set: u8,
        binding: AdvisedExecutionBinding<'_>,
        row: &RegistrationDescriptor,
    ) -> Result<(), AdvisedExecutionError> {
        if *row != self.row {
            return Err(AdvisedExecutionError::Context);
        }
        self.check_binding(binding)?;
        Self::check_context(checked, row, parameter_set)?;
        let program = checked.preprocessing().program();
        let statement = checked.statement();
        if program.binding_digest() != &self.key_digest
            || parameter_set != self.parameter_set
            || checked.trace_exponent() != self.log_T
            || statement.device != self.execution.statement.device
        {
            return Err(AdvisedExecutionError::Context);
        }
        match (self.continuations, statement.continuation.as_ref()) {
            (false, None) => {}
            (true, Some(block)) if block.index() < self.execution.n_max => {
                if block.has_output()
                    && block
                        .index()
                        .checked_add(1)
                        .is_none_or(|next| next >= self.execution.n_max)
                {
                    return Err(AdvisedExecutionError::Cap);
                }
                checked
                    .preprocessing()
                    .admit_continuation_with_registration(
                        checked.trace_exponent().get(),
                        u8::try_from(checked.log_K_ram())
                            .map_err(|_| AdvisedExecutionError::Context)?,
                        self.execution.n_max,
                        Some(&self.row),
                    )
                    .map_err(|_| AdvisedExecutionError::ContinuationAdmission)?;
            }
            _ => {
                return Err(AdvisedExecutionError::Context);
            }
        }
        Ok(())
    }
}

/// Reads the registration digest that `common_payload` writes after its tag, five
/// words and key digest.
pub(crate) fn payload_registration(canonical: &[u8]) -> Option<DescriptorDigest> {
    let (tag, rest) = canonical.split_first_chunk::<32>()?;
    let (_, rest) = rest.split_at_checked(5 * 8 + 32)?;
    let (digest, _) = rest.split_first_chunk::<32>()?;
    (*tag == ProtocolTag::AdvisedExecution.bytes()).then_some(DescriptorDigest(*digest))
}

fn common_payload(
    statement: &Statement,
    (entry_pc, log_T): (u64, TraceExponent),
    row: &RegistrationDescriptor,
    key_digest: &[u8; 32],
    n_max: u32,
    parameter_set: u8,
    identity_wire: &[u8],
) -> Result<Vec<u8>, PayloadError> {
    let fields = row.fields();
    let device = &statement.device;
    let layout = &device.memory_layout;
    let mut out = PayloadBuffer::new();
    out.push(&ProtocolTag::AdvisedExecution);
    for value in [
        u64::from(fields.hash_suite),
        u64::from(fields.configuration.mask()),
        u64::from(fields.program_modes == 2),
        u64::from(fields.commitment_backend),
        u64::from(parameter_set),
    ] {
        out.push(&Word::new(value, u64::MAX)?);
    }
    out.push(&Digest256(*key_digest));
    out.push(&Digest256(row.digest().0));
    for value in [
        entry_pc,
        u64::from(log_T.get()),
        u64::from(n_max),
        layout.get_lowest_address(),
    ]
    .into_iter()
    .chain(memory_layout_words(layout))
    {
        out.push(&Word::new(value, u64::MAX)?);
    }
    out.push(&PaddedBytes::new(&device.inputs, layout.max_input_size)?);
    out.push(&PaddedBytes::new(&device.outputs, layout.max_output_size)?);
    out.push(&Word::new(u64::from(device.panic), 1)?);
    out.push(&Word::new(1, 1)?);
    out.push(&PaddedBytes::new(
        identity_wire,
        identity_wire.len() as u64,
    )?);
    Ok(out.into_bytes())
}

#[cfg(all(test, feature = "test-utils"))]
#[path = "execution_tests.rs"]
mod tests;
