//! Profiling envelope for canonical complete WhirBits verification.

use crate::envelope::{DeviceRef, FrameError, Reader, INPUT_LIMIT};
#[cfg(feature = "host-test-utils")]
use crate::memory::CONFIGURATION as NODE_CONFIGURATION;
#[cfg(feature = "host-test-utils")]
use binary_jolt_arith::Addon;
use binary_jolt_arith::{Configuration, TraceExponent};
#[cfg(feature = "host-test-utils")]
use binary_jolt_verifier::admission::descriptor::DomainError;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    advice::AdvicePolicy,
    continuation::Role,
    format::ProofKind,
    key::{registered_key_prefix, ProgramKey},
    preprocessing::VerifierPreprocessing,
    proof::{check_registered_execution_prefix_for, check_trace_exponent, inspect, Header},
    statement::Statement,
    whir::WhirBits,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_transcript::PROTOCOL_ID;

pub const OUTER_MAGIC: &[u8; 8] = b"KRVO0001";
pub const OUTER_SUCCESS: u64 = 0x4b52_564f_5041_5353;
pub const REQUEST_END: u8 = 1;
pub const ENTROPY_LIMIT: usize = 4096;
#[cfg(feature = "host-test-utils")]
pub const RV64IM_CONFIGURATION: Configuration = Configuration::RV64I.with(Addon::M);

#[cfg(feature = "host-test-utils")]
pub fn rv64im_row() -> Result<RegistrationDescriptor, DomainError> {
    rows::benchmark(RV64IM_CONFIGURATION, 2)
}

pub fn has_exact_length(bytes: &[u8]) -> bool {
    bytes
        .first_chunk()
        .is_some_and(|len| u64::from_le_bytes(*len) == bytes.len() as u64)
}

#[derive(Clone, Copy)]
pub enum ProgramPayload<'a> {
    Public(&'a [u8]),
    Committed(&'a [u8]),
}

pub struct Input<'a> {
    pub configuration: Configuration,
    pub statement: Statement,
    pub entropy: &'a [u8],
    pub program: ProgramPayload<'a>,
    pub proof: &'a [u8],
    pub memory: MemoryConfig,
}

pub struct Prepared<'a> {
    pub preprocessing: VerifierPreprocessing<WhirBits>,
    pub header: Header<'a>,
}

impl<'a> Input<'a> {
    #[cfg(feature = "host-test-utils")]
    pub fn uses_scoped_integer_admission(&self) -> bool {
        scoped_integer_configuration(self.configuration)
    }

    #[cfg(feature = "host-test-utils")]
    pub fn integer_admission(&self) -> Result<RegistrationDescriptor, u64> {
        let ProgramPayload::Committed(key) = self.program else {
            return Err(60);
        };
        let (digest, _) = registered_key_prefix(key).map_err(|_| 52u64)?;
        let row = if self.configuration == RV64IM_CONFIGURATION {
            rv64im_row()
        } else if self.configuration == NODE_CONFIGURATION {
            rows::benchmark(NODE_CONFIGURATION, 2)
        } else {
            return Err(42);
        }
        .map_err(|_| 62u64)?;
        if row.digest() == digest {
            return Ok(row);
        }
        Err(52)
    }

    /// A pinned context authenticates the full statement and serialized key before preparation.
    /// The profiling transport uses an entropy tape; the pinned transport requires an empty tape.
    pub fn parse(bytes: &'a [u8], pinned_context: Option<&[u8]>) -> Result<Self, u64> {
        Self::parse_checked(bytes, pinned_context).map_err(FrameError::status)
    }

    pub fn parse_checked(
        bytes: &'a [u8],
        pinned_context: Option<&[u8]>,
    ) -> Result<Self, FrameError> {
        if bytes.len() > INPUT_LIMIT || !has_exact_length(bytes) {
            return Err(FrameError::Wire(40));
        }
        if let Some(expected) = pinned_context {
            if bytes
                .get(8..)
                .is_none_or(|body| !body.starts_with(expected))
            {
                return Err(FrameError::Wire(60));
            }
        }
        let mut reader = Reader::new(bytes.get(8..).ok_or(40u64)?);
        if reader.take(8)? != OUTER_MAGIC || reader.take(PROTOCOL_ID.len())? != PROTOCOL_ID {
            return Err(FrameError::Wire(41));
        }
        let configuration =
            Configuration::from_mask(u16::try_from(reader.word()?).map_err(|_| 42u64)?)
                .ok_or(42u64)?;
        if !configuration.xkeccak() {
            #[cfg(not(feature = "host-test-utils"))]
            return Err(FrameError::Wire(42));
            #[cfg(feature = "host-test-utils")]
            if configuration != RV64IM_CONFIGURATION || pinned_context.is_none() {
                return Err(FrameError::Wire(42));
            }
        }
        let mode = reader.word()?;
        let memory = MemoryConfig {
            max_input_size: reader.word()?,
            max_output_size: reader.word()?,
            max_trusted_advice_size: reader.word()?,
            max_untrusted_advice_size: reader.word()?,
            stack_size: reader.word()?,
            heap_size: reader.word()?,
            program_size: Some(reader.word()?),
        };
        if memory.max_trusted_advice_size != 0 || memory.max_untrusted_advice_size != 0 {
            return Err(FrameError::Wire(44));
        }
        let memory_layout = MemoryLayout::try_new(&memory).map_err(|_| 45u64)?;
        let inputs = reader.blob()?;
        let outputs = reader.blob()?;
        if inputs.len() as u64 > memory.max_input_size
            || outputs.len() as u64 > memory.max_output_size
        {
            return Err(FrameError::Wire(46));
        }
        let entropy = reader.blob()?;
        if entropy.len() > ENTROPY_LIMIT || entropy.is_empty() != pinned_context.is_some() {
            return Err(FrameError::Wire(47));
        }
        let payload = reader.blob()?;
        let program = match mode {
            0 => ProgramPayload::Public(payload),
            1 => ProgramPayload::Committed(payload),
            _ => return Err(FrameError::Wire(48)),
        };
        let context_end = bytes.len() - reader.remaining();
        if let Some(expected) = pinned_context {
            if mode != 1 || context_end - 8 != expected.len() {
                return Err(FrameError::Wire(60));
            }
        }
        // The trusted context excludes padding. The next word frames the aligned proof.
        let padding = context_end.wrapping_neg() & 7;
        if reader.take(padding)?.iter().any(|&byte| byte != 0) {
            return Err(FrameError::Wire(49));
        }
        let proof = reader.blob()?;
        let _ = Self::proof_kind(configuration)
            .read(proof)
            .map_err(|error| FrameError::Format { status: 53, error })?;
        if let ProgramPayload::Committed(key) = program {
            registered_key_prefix(key).map_err(|error| FrameError::Format { status: 52, error })?;
        }
        // The pinned transport ends with a nonzero byte.
        if pinned_context.is_some() && reader.take(1)? != [REQUEST_END] {
            return Err(FrameError::Wire(61));
        }
        if !reader.empty() {
            return Err(FrameError::Wire(49));
        }
        Ok(Self {
            configuration,
            entropy,
            program,
            proof,
            memory,
            statement: Statement {
                continuation: None,
                device: DeviceRef {
                    inputs,
                    outputs,
                    panic: false,
                    layout: memory_layout,
                }
                .to_device(),
            },
        })
    }

    pub fn check_proof_kind(configuration: Configuration, proof: &[u8]) -> Result<(), u64> {
        Self::proof_kind(configuration)
            .read(proof)
            .map(|_| ())
            .map_err(|_| 53)
    }

    fn proof_kind(configuration: Configuration) -> ProofKind {
        if configuration.xbigint() {
            ProofKind::Bigint
        } else if configuration.m() {
            ProofKind::Integer
        } else {
            ProofKind::RegisteredNative
        }
    }

    #[cfg(feature = "host-test-utils")]
    pub fn trace_exponent(&self) -> Result<TraceExponent, u64> {
        self.registered_trace(self.admission()?.selected_row())
    }

    fn registered_trace(&self, row: &RegistrationDescriptor) -> Result<TraceExponent, u64> {
        let position = self
            .statement
            .continuation
            .as_ref()
            .map_or((Role::Single, 0), |block| (block.role(), block.index()));
        let trace = check_registered_execution_prefix_for(
            self.proof,
            position,
            &self.statement.device.memory_layout,
            self.configuration,
            row.digest(),
            AdvicePolicy::Forbid,
        )
        .map_err(|_| 53u64)?;
        check_trace_exponent(trace, Some(row)).map_err(|_| 53u64)?;
        Ok(trace)
    }

    pub fn prepare_committed(&self, bytes: &[u8]) -> Result<Prepared<'a>, u64> {
        self.prepare_header(self.committed_preprocessing(bytes)?)
    }

    fn committed_preprocessing(
        &self,
        bytes: &[u8],
    ) -> Result<VerifierPreprocessing<WhirBits>, u64> {
        let admission = self.admission()?;
        let row = admission.selected_row();
        self.registered_trace(row)?;
        let key =
            ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission)
                .map_err(|_| 52u64)?;
        Ok(VerifierPreprocessing::committed(key, (), &admission))
    }

    pub(crate) fn prepare_header(
        &self,
        preprocessing: VerifierPreprocessing<WhirBits>,
    ) -> Result<Prepared<'a>, u64> {
        let header = inspect(self.proof, &preprocessing, &self.statement).map_err(|_| 53u64)?;
        Ok(Prepared {
            preprocessing,
            header,
        })
    }
}

#[cfg(feature = "host-test-utils")]
fn scoped_integer_configuration(configuration: Configuration) -> bool {
    matches!(configuration, RV64IM_CONFIGURATION | NODE_CONFIGURATION)
}

/// Returns the receipt only after the ordinary verifier has checked the pinned statement.
pub fn verify_pinned(bytes: &[u8], context: &[u8]) -> Result<u64, u64> {
    Input::parse(bytes, Some(context))?.verify_observed(|_| {})
}

#[derive(Clone, Copy)]
pub enum Phase {
    Decode = 1,
    Verify = 2,
    Export = 3,
}

impl Input<'_> {
    pub(super) fn admission(&self) -> Result<Admission, u64> {
        #[cfg(feature = "host-test-utils")]
        if matches!(self.program, ProgramPayload::Committed(_))
            && self.uses_scoped_integer_admission()
        {
            let row = self.integer_admission()?;
            return Admission::admit(DescriptorPolicy::experimental(), &row.encode())
                .map_err(|_| 62);
        }
        let mode = match self.program {
            ProgramPayload::Public(_) => 1,
            ProgramPayload::Committed(_) => 2,
        };
        let row = rows::fixture(self.configuration, mode).map_err(|_| 62u64)?;
        Admission::admit(DescriptorPolicy::release(), &row.encode()).map_err(|_| 62)
    }

    pub fn verify_observed(&self, mut phase: impl FnMut(Phase)) -> Result<u64, u64> {
        use binary_jolt_verifier::verifier::{verify, ByteAdmission, VerifyRequest};

        let ProgramPayload::Committed(key) = self.program else {
            return Err(60);
        };
        let preprocessing = self.committed_preprocessing(key)?;
        phase(Phase::Decode);
        let mut admitted = false;
        let result = verify(
            VerifyRequest::bytes(
                &preprocessing,
                &self.statement,
                self.proof,
                ByteAdmission::Execution,
                Single::default(),
            )
            .on_decoded(|| {
                admitted = true;
                phase(Phase::Verify);
            }),
        );
        if !admitted {
            return Err(53);
        }
        phase(Phase::Export);
        result.map_err(|_| 58u64)?;
        Ok(OUTER_SUCCESS)
    }
}
