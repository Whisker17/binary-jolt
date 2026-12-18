//! Integer-section messages in transcript order for the registered proof envelope.
//!
//! Decoding is structural: fixed-prime Fq values must be below q; sampled
//! values must be below the planned interval's upper end. After prime replay,
//! [`super::piop::verify`] rejects non-canonical residues with `PiopError::Encoding`
//! before using or absorbing each value. It absorbs the canonical wire integers,
//! never a modular reduction. Exact-q grinding is also checked there.
//!
//! The admitted context fixes nonce presence and message widths. Each positive
//! site sends a single LE64 nonce immediately before its draw.

pub(crate) mod wire;

use super::{
    auxiliary::AuxError,
    bridge::committed::CoverageProof,
    exponent::{proof::WireShape, BitzError},
    piop::PiopProof,
    prepared::{ArithmeticShape, PreparedInteger},
    sparse::EndpointValues,
};
use crate::admission::descriptor::{envelope, DescriptorDigest, DomainError};
use crate::admission::wire_bound::BackendWireBound;
use crate::{
    chains::Chains,
    commitment::BitsCommitmentScheme,
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::ProofKind,
    program::ProgramShape,
    stages::reduce::cycles::columns::PARTIALS,
    statement::{CheckedInputs, FamilyDescriptor},
    transcript::BinaryJoltTranscript,
    whir::wire::WhirOpeningSpan,
};
use jolt_field::F128;
use wire::{write_nonce, write_values, Reader, WireBound};

/// Trusted statement data, already bound before the original commitment.
/// `FamilyDescriptor` retains counts, P7 placement, log T, native layout and
/// the retained binary/Keccak descriptors; the planner is absent for empty M.
#[derive(Clone, Copy)]
pub struct IntegerContext<'a> {
    families: &'a FamilyDescriptor,
    prepared: &'a PreparedInteger,
    program_shape: ProgramShape,
    role: Role,
}

impl<'a> IntegerContext<'a> {
    pub(crate) fn from_checked<S: BitsCommitmentScheme>(
        checked: &'a CheckedInputs<'_, S>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Ok(Self {
            families: checked.families(),
            prepared: checked.prepared_integer()?,
            program_shape: checked.program_shape(),
            role: checked.role(),
        })
    }

    /// The context a `role` proof over `families` will be admitted with,
    /// before the proof exists.
    pub(crate) fn staged(
        families: &'a FamilyDescriptor,
        prepared: &'a PreparedInteger,
        program_shape: ProgramShape,
        role: Role,
    ) -> Self {
        Self {
            families,
            prepared,
            program_shape,
            role,
        }
    }

    /// The admitted native descriptor reused by coverage verification and its codec.
    pub fn families(&self) -> &'a FamilyDescriptor {
        self.families
    }

    pub fn prepared(&self) -> &'a PreparedInteger {
        self.prepared
    }

    pub fn program_shape(&self) -> ProgramShape {
        self.program_shape
    }

    pub fn role(&self) -> Role {
        self.role
    }
}

/// One copy of each prover message. Empty M executions retain coverage but
/// carry no arithmetic prelude, partial commitment, exponent or sparse prologue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegerProof<B = Vec<u8>> {
    pub registration: Option<DescriptorDigest>,
    pub arithmetic: Option<ArithmeticProof<B>>,
    pub coverage: CoverageProof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArithmeticProof<B = Vec<u8>> {
    pub prime_nonce: Option<u32>,
    pub piop: PiopProof,
    pub auxiliary: Option<AuxiliaryProof<B>>,
    pub partials: Vec<u128>,
    pub exponent: B,
    pub splits: Vec<F128>,
    pub prologue_nonce: Option<u64>,
    pub sparse_endpoints: Vec<EndpointValues>,
}

/// The one planned auxiliary source, whose messages occur in its commit session, the outer
/// reduction and its opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxiliaryProof<B = Vec<u8>> {
    pub commitment: B,
    pub partials: [F128; PARTIALS],
    pub opening: B,
}

impl<B> IntegerProof<B> {
    /// Reads the shared payload under a plan-determined grammar; framing is supplied by its route.
    pub(crate) fn decode_payload<'a>(
        bytes: &'a [u8],
        context: &IntegerContext<'_>,
    ) -> Result<Self, ProofDecodeError>
    where
        B: From<&'a [u8]>,
    {
        let registration = context.families.registration_digest();
        let mut reader = Reader::new(bytes);
        let shape = context.prepared.arithmetic();
        let mut arithmetic = shape
            .map(|shape| {
                let chains =
                    Chains::of_families(Some(&shape.plan.schedule.levels), context.families)?;
                ArithmeticProof::read_head(&mut reader, shape, chains)
            })
            .transpose()?;
        let coverage =
            CoverageProof::read_prepared(&mut reader, context.families, context.prepared)?;
        if let (Some((arithmetic, commitment)), Some(shape)) = (&mut arithmetic, shape) {
            arithmetic.read_tail(&mut reader, shape, commitment.take())?;
        }
        let arithmetic = arithmetic.map(|(proof, _)| proof);
        reader.finish()?;
        Ok(Self {
            registration,
            arithmetic,
            coverage,
        })
    }
}

impl ArithmeticProof {
    pub(crate) fn wire_bound(shape: &ArithmeticShape) -> Result<u64, ProofDecodeError> {
        let mut bound = WireBound::default();
        bound.nonces(shape.prime_nonce_bits, 1)?;
        bound.append(PiopProof::wire_bound(&shape.layout)?)?;
        if let Some(source) = &shape.auxiliary {
            let backend = BackendWireBound::public(source.geometry(), source.parameters())
                .map_err(|_| ProofDecodeError::Scheme)?;
            bound.append(backend.framed_commitment_bytes)?;
            bound.fields(PARTIALS)?;
            bound.append(backend.framed_opening_bytes)?;
        }
        bound.fields(shape.terminal_columns)?;
        bound.append(shape.exponent.wire_bound()?)?;
        bound.fields(shape.leaves.split_count)?;
        bound.append(shape.sparse.wire_bound()?)?;
        Ok(bound.bytes())
    }
}

impl IntegerProof {
    /// Maximum number of bytes sent by the admitted integer plan.
    pub(crate) fn wire_bound(context: &IntegerContext<'_>) -> Result<u64, ProofDecodeError> {
        let mut bound = WireBound::default();
        if let Some(shape) = context.prepared.arithmetic() {
            bound.append(ArithmeticProof::wire_bound(shape)?)?;
        }
        let placement = context
            .families
            .integer_placement()
            .ok_or(ProofDecodeError::ProofShape)?;
        // Bigint or Keccak already charges the shared router.slots exit when present.
        let owns_exit =
            !context.families.has_bigint_classes() && context.families.keccak_ports().is_empty();
        bound.append(
            context
                .prepared
                .coverage()
                .wire_bound(placement, owns_exit)?,
        )?;
        Ok(bound.bytes())
    }

    pub fn decode(bytes: &[u8], context: &IntegerContext<'_>) -> Result<Self, ProofDecodeError> {
        let bytes = envelope::read_context_prefix(bytes, context, ProofKind::Arithmetic)?;
        Self::decode_payload(bytes, context)
    }

    /// Encodes the coverage segment with the composed arithmetic source inventory.
    /// Component tools use the same boundary as the full integer codec.
    pub fn encode_coverage(
        &self,
        context: &IntegerContext<'_>,
    ) -> Result<Vec<u8>, ProofDecodeError> {
        self.coverage
            .encode_prepared(context.families(), context.prepared)
    }

    /// Rejects values whose shape or presence disagrees with trusted context.
    /// The same owner decoders validate the resulting byte stream once.
    pub fn encode(&self, context: &IntegerContext<'_>) -> Result<Vec<u8>, ProofDecodeError> {
        let mut out = Vec::new();
        envelope::write_prefix(
            &mut out,
            context.families.registration_digest(),
            ProofKind::Arithmetic,
        )?;
        self.append_payload(context, &mut out)?;
        Ok(out)
    }

    pub(crate) fn append_payload(
        &self,
        context: &IntegerContext<'_>,
        out: &mut Vec<u8>,
    ) -> Result<(), ProofDecodeError> {
        if self.registration != context.families.registration_digest() {
            return Err(DomainError::Context("header registration").into());
        }
        let start = out.len();
        match (&self.arithmetic, context.prepared.arithmetic()) {
            (Some(proof), Some(shape)) => proof.write_head(out, shape)?,
            (None, None) => {}
            _ => return Err(ProofDecodeError::ProofShape),
        }
        out.extend(self.encode_coverage(context)?);
        if let Some(proof) = &self.arithmetic {
            proof.write_tail(out);
        }
        let payload = out.get(start..).ok_or(ProofDecodeError::ProofShape)?;
        if Self::decode_payload(payload, context)? != *self {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(())
    }
}

impl<B> ArithmeticProof<B> {
    pub(crate) fn read_head<'a>(
        reader: &mut Reader<'a>,
        shape: &ArithmeticShape,
        chains: Chains<'_>,
    ) -> Result<(Self, Option<B>), ProofDecodeError>
    where
        B: From<&'a [u8]>,
    {
        let prime_nonce = reader
            .nonce(shape.prime_nonce_bits)?
            .map(u32::try_from)
            .transpose()
            .map_err(|_| ProofDecodeError::ProofShape)?;
        let (piop, length) =
            PiopProof::read_prefix(reader.remaining(), &shape.layout, shape.fq_bound)?;
        let _ = reader.take(length)?;
        let commitment = shape
            .auxiliary
            .as_ref()
            .map(|source| {
                let length = source
                    .commitment_prefix(reader.remaining())
                    .map_err(aux_error)?;
                Ok::<_, ProofDecodeError>(B::from(reader.take(length)?))
            })
            .transpose()?;
        let partials = reader.integers(shape.terminal_columns)?;
        let length = if chains.has_shared_ticks() {
            WireShape::with_ticks::<BinaryJoltTranscript>(&shape.plan.schedule.levels, chains)?
                .read_prefix(reader.remaining())?
        } else {
            shape.exponent.read_prefix(reader.remaining())?
        };
        let exponent = B::from(reader.take(length)?);
        let splits = reader.values(shape.leaves.split_count)?;
        let prologue_nonce = reader.nonce(shape.sparse.prologue_bits()?)?;
        let sparse_endpoints = shape.sparse.read_endpoints(reader)?;
        Ok((
            Self {
                prime_nonce,
                piop,
                auxiliary: None,
                partials,
                exponent,
                splits,
                prologue_nonce,
                sparse_endpoints,
            },
            commitment,
        ))
    }

    pub(crate) fn read_tail<'a>(
        &mut self,
        reader: &mut Reader<'a>,
        shape: &ArithmeticShape,
        commitment: Option<B>,
    ) -> Result<(), ProofDecodeError>
    where
        B: From<&'a [u8]>,
    {
        match (shape.auxiliary.as_ref(), commitment) {
            (Some(source), Some(commitment)) => {
                let partials = reader
                    .values(PARTIALS)?
                    .try_into()
                    .map_err(|_| ProofDecodeError::ProofShape)?;
                let schedule = source.schedule().map_err(|_| ProofDecodeError::Scheme)?;
                let opening = WhirOpeningSpan::read_prefix(reader.remaining(), &schedule)
                    .ok_or(ProofDecodeError::Scheme)?;
                let _ = reader.take(opening.as_bytes().len())?;
                self.auxiliary = Some(AuxiliaryProof {
                    commitment,
                    partials,
                    opening: B::from(opening.as_bytes()),
                });
            }
            (None, None) => {}
            _ => return Err(ProofDecodeError::ProofShape),
        }
        Ok(())
    }
}

impl<B: AsRef<[u8]>> ArithmeticProof<B> {
    pub(crate) fn write_head(
        &self,
        out: &mut Vec<u8>,
        shape: &ArithmeticShape,
    ) -> Result<(), ProofDecodeError> {
        if self.auxiliary.is_some() != shape.auxiliary.is_some() {
            return Err(ProofDecodeError::ProofShape);
        }
        write_nonce(out, shape.prime_nonce_bits, self.prime_nonce.map(u64::from))?;
        self.piop.write(out)?;
        if let Some(auxiliary) = &self.auxiliary {
            out.extend_from_slice(auxiliary.commitment.as_ref());
        }
        for value in &self.partials {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(self.exponent.as_ref());
        write_values(out, &self.splits);
        write_nonce(out, shape.sparse.prologue_bits()?, self.prologue_nonce)?;
        shape.sparse.write_endpoints(out, &self.sparse_endpoints)?;
        Ok(())
    }

    pub(crate) fn write_tail(&self, out: &mut Vec<u8>) {
        if let Some(auxiliary) = &self.auxiliary {
            write_values(out, &auxiliary.partials);
            out.extend_from_slice(auxiliary.opening.as_ref());
        }
    }
}

fn aux_error(error: AuxError) -> ProofDecodeError {
    match error {
        AuxError::Bitz(BitzError::Decode(error)) => error,
        AuxError::Plan
        | AuxError::Rate { .. }
        | AuxError::Presence
        | AuxError::Commitment
        | AuxError::Parameters { .. }
        | AuxError::Term
        | AuxError::Opening
        | AuxError::Whir(_)
        | AuxError::Bitz(_)
        | AuxError::Sumcheck(_)
        | AuxError::Points(_)
        | AuxError::Payload(_)
        | AuxError::Transcript(_) => ProofDecodeError::Scheme,
    }
}
