//! Canonical commitment and opening encodings.

use super::field::{pack, OpeningElement};
use super::{
    error::{checked_product, try_vec, WhirError, WhirPart, WhirPhase},
    fold::{FoldForm, RoundRecord},
    merkle::{Digest, DigestLanes, Leaves},
    params::{Level, ParameterSet, Queries, Schedule, TraceContext, TraceOpening},
};
#[cfg(test)]
use crate::{admission::descriptor::DomainError, error::ProofDecodeError};
use crate::{
    commitment::{BitsGeometry, BitsWire, ByteSink, StaticGeometry, StaticOpeningWire, StaticWire},
    grinding::GrindBits,
    native_nonce,
    sponge::extend_lanes,
};
use jolt_field::{CanonicalBytes, CanonicalEncoding};

const PARAMETER_SET_MARKER: u8 = 0xff;

/// Commit-time root and, at a Johnson level 0, the commit samples
/// `y_1 = p̂(z_1), y_2 = p̂(z_2)` of `docs/book/src/02-commitment.md`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirCommitment {
    /// Public trace code parameters; static encodings always retain the default.
    pub parameters: ParameterSet,
    pub root: Digest,
    pub samples: Vec<OpeningElement>,
}

/// The message sent after a level's fold rounds. `overflow` holds the
/// level's [`Level::overflow_len`] high coefficients `h_K, …, h_(K+k−1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WhirLevelMessage {
    /// The next oracle's root, the overflow, then the configured
    /// out-of-domain evaluations.
    Intermediate {
        root: Digest,
        overflow: Vec<OpeningElement>,
        values: Vec<OpeningElement>,
    },
    /// The last folded message, in low-variable-first index order, then the overflow.
    Final {
        values: Vec<OpeningElement>,
        overflow: Vec<OpeningElement>,
    },
}

impl WhirLevelMessage {
    /// The level's overflow `h_K, …, h_(K+k−1)`, empty at a scalar level.
    pub fn overflow(&self) -> &[OpeningElement] {
        match self {
            Self::Intermediate { overflow, .. } | Self::Final { overflow, .. } => overflow,
        }
    }
}

/// A level's messages and Merkle multiproof. Leaves and digests hold their canonical
/// bytes as little-endian lanes. Position order is ascending; positions themselves
/// are drawn by the verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirLevelProof {
    /// One record per fold round, of the level kind's fold form.
    pub rounds: Vec<RoundRecord>,
    pub round_nonces: Vec<Option<u32>>,
    pub batch_nonce: Option<u32>,
    pub message: WhirLevelMessage,
    /// Present exactly when the level's schedule requires proof of work.
    pub nonce: Option<u32>,
    pub leaves: Leaves,
    pub digests: Vec<DigestLanes>,
}

/// Opening messages in protocol order; the geometry determines every fixed size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhirOpeningProof {
    /// Public context retained for canonical nonce widths; encoded in the commitment.
    pub parameters: ParameterSet,
    pub bridge_nonce: Option<u32>,
    pub levels: Vec<WhirLevelProof>,
    pub closing_rounds: Vec<[OpeningElement; 2]>,
    pub closing_nonces: Vec<Option<u32>>,
}

/// Static levels share the trace grammar; their final round owns the terminal nonce.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticOpeningProof {
    opening: WhirOpeningProof,
    schedule: Schedule,
    geometry: StaticGeometry,
}

impl StaticOpeningProof {
    pub fn new(opening: WhirOpeningProof, geometry: StaticGeometry) -> Result<Self, WhirError> {
        let schedule = Schedule::static_opening(geometry)?;
        opening.validate(&schedule)?;
        Ok(Self {
            opening,
            schedule,
            geometry,
        })
    }

    pub fn opening(&self) -> &WhirOpeningProof {
        &self.opening
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn validate_context(&self, geometry: StaticGeometry) -> Result<(), WhirError> {
        if self.geometry != geometry {
            return Err(WhirError::StaticOpeningContextMismatch {
                expected: geometry,
                actual: self.geometry,
            });
        }
        Ok(())
    }
}

impl StaticOpeningWire for StaticOpeningProof {
    fn write(&self, out: &mut Vec<u8>) {
        self.opening.write_with_schedule(out, Some(&self.schedule));
    }

    fn read(bytes: &[u8], geometry: StaticGeometry) -> Option<Self> {
        let schedule = Schedule::static_opening(geometry).ok()?;
        let opening = WhirOpeningProof::decode(bytes, &schedule, ParameterSet::UNPREFIXED)?;
        Some(Self {
            opening,
            schedule,
            geometry,
        })
    }
}

impl WhirCommitment {
    fn write_canonical(&self, out: &mut impl ByteSink) {
        out.append(&self.root);
        for value in &self.samples {
            let mut bytes = [0; 16];
            value.to_bytes_le(&mut bytes);
            out.append(&bytes);
        }
    }

    pub(crate) fn validate(&self, schedule: &Schedule) -> Result<(), WhirError> {
        if schedule.levels().is_empty() {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected: 1,
                actual: 0,
            });
        }
        Self::check_length(
            WhirPart::CommitSamples,
            schedule.commit_samples(),
            self.samples.len(),
        )
    }

    pub(super) fn check_length(
        part: WhirPart,
        expected: usize,
        actual: usize,
    ) -> Result<(), WhirError> {
        if expected == actual {
            Ok(())
        } else {
            Err(WhirError::Shape {
                part,
                expected,
                actual,
            })
        }
    }

    pub(crate) fn decode(
        bytes: &[u8],
        schedule: &Schedule,
        parameters: ParameterSet,
    ) -> Option<Self> {
        Self::decode_samples(bytes, schedule.commit_samples(), parameters)
    }

    fn decode_samples(bytes: &[u8], count: usize, parameters: ParameterSet) -> Option<Self> {
        if bytes.len() != Self::root_and_samples_length(count) {
            return None;
        }
        let mut reader = Reader::new(bytes);
        let root = reader.digest()?;
        let samples = reader.elements(WhirPart::CommitSamples, count)?;
        Some(Self {
            parameters,
            root,
            samples,
        })
    }

    /// The root and 16 bytes per commit sample: 32 or 64 bytes.
    pub fn canonical_length(schedule: &Schedule) -> usize {
        Self::root_and_samples_length(schedule.commit_samples())
    }

    pub(crate) fn encoded_length(schedule: &Schedule, parameters: ParameterSet) -> usize {
        Self::canonical_length(schedule)
            + Self::encoded_parameters(parameters).map_or(0, |prefix| prefix.len())
    }

    pub(crate) fn public_trace_encoded_length(
        geometry: BitsGeometry,
        parameters: ParameterSet,
    ) -> Result<usize, WhirError> {
        let samples = Schedule::public_trace_commit_samples(geometry, parameters)?;
        Ok(Self::root_and_samples_length(samples)
            + Self::encoded_parameters(parameters).map_or(0, |prefix| prefix.len()))
    }

    /// Advice uses the public level-zero commitment grammar and a fixed parameter set.
    pub(crate) fn read_public_trace(
        bytes: &[u8],
        geometry: BitsGeometry,
        parameters: ParameterSet,
    ) -> Option<Self> {
        let bytes = match Self::encoded_parameters(parameters) {
            Some(prefix) => bytes.strip_prefix(prefix.as_slice())?,
            None => bytes,
        };
        let count = Schedule::public_trace_commit_samples(geometry, parameters).ok()?;
        Self::decode_samples(bytes, count, parameters)
    }

    fn root_and_samples_length(samples: usize) -> usize {
        32 + 16 * samples
    }

    fn encoded_parameters(parameters: ParameterSet) -> Option<[u8; 2]> {
        (parameters != ParameterSet::UNPREFIXED).then_some([PARAMETER_SET_MARKER, parameters.id()])
    }

    pub(crate) fn has_parameter_prefix(bytes: &[u8], parameters: ParameterSet) -> bool {
        Self::encoded_parameters(parameters).is_none_or(|prefix| bytes.starts_with(&prefix))
    }

    /// Validates the complete commitment grammar without constructing lane values.
    pub(crate) fn first_pass(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
    ) -> Option<ParameterSet> {
        let (body, schedule, parameters) = Self::wire_context(bytes, geometry, opening)?;
        (body.len() == Self::canonical_length(&schedule)).then_some(parameters)
    }

    /// Decodes the commitment of a trace that `opening` opens: its commit
    /// samples are those of that opening's level 0.
    pub fn read_for(bytes: &[u8], geometry: BitsGeometry, opening: TraceOpening) -> Option<Self> {
        let (body, schedule, parameters) = Self::wire_context(bytes, geometry, opening)?;
        Self::decode(body, &schedule, parameters)
    }

    /// The commitment always uses the configured level-zero geometry.
    fn commit_schedule(
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
    ) -> Option<Schedule> {
        TraceContext::for_opening(geometry, parameters, opening)
            .ok()
            .map(TraceContext::into_schedule)
    }

    fn parameter_prefix(bytes: &[u8], unprefixed_length: usize) -> Option<(&[u8], ParameterSet)> {
        if bytes.len() == unprefixed_length {
            return Some((bytes, ParameterSet::UNPREFIXED));
        }
        let (&marker, bytes) = bytes.split_first()?;
        if marker != PARAMETER_SET_MARKER {
            return None;
        }
        let (&encoded_set, bytes) = bytes.split_first()?;
        let parameters = ParameterSet::new(encoded_set).ok()?;
        (parameters != ParameterSet::UNPREFIXED).then_some((bytes, parameters))
    }

    #[cfg(test)]
    pub(crate) fn check_admitted_parameter_set(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
        expected: u16,
    ) -> Result<(), ProofDecodeError> {
        let baseline = Self::commit_schedule(geometry, ParameterSet::UNPREFIXED, opening)
            .ok_or(ProofDecodeError::Scheme)?;
        let (_, parameters) = Self::parameter_prefix(bytes, Self::canonical_length(&baseline))
            .ok_or(ProofDecodeError::Scheme)?;
        if u16::from(parameters.id()) != expected {
            return Err(DomainError::Context("parameter set").into());
        }
        Ok(())
    }

    fn wire_context(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
    ) -> Option<(&[u8], Schedule, ParameterSet)> {
        let unprefixed = Self::commit_schedule(geometry, ParameterSet::UNPREFIXED, opening)?;
        let (body, parameters) =
            Self::parameter_prefix(bytes, Self::canonical_length(&unprefixed))?;
        let schedule = if parameters == ParameterSet::UNPREFIXED {
            unprefixed
        } else {
            Self::commit_schedule(geometry, parameters, opening)?
        };
        Some((body, schedule, parameters))
    }

    /// Decode a commitment against an explicit test schedule, without changing its wire grammar.
    #[cfg(feature = "test-utils")]
    pub fn read_with_schedule(bytes: &[u8], schedule: &Schedule) -> Option<Self> {
        Self::decode(bytes, schedule, ParameterSet::UNPREFIXED)
    }
}

impl BitsWire for WhirCommitment {
    fn transcript_parameter_set(&self) -> u8 {
        self.parameters.id()
    }

    fn send_commitment(&self, send: impl FnOnce(&[u8], &[OpeningElement])) {
        send(&self.root, &self.samples);
    }

    fn write(&self, out: &mut Vec<u8>) {
        if let Some(prefix) = Self::encoded_parameters(self.parameters) {
            out.extend_from_slice(&prefix);
        }
        self.write_canonical(out);
    }

    /// The public-mode grammar; [`WhirCommitment::read_for`] decodes either mode.
    fn read(bytes: &[u8], geometry: BitsGeometry) -> Option<Self> {
        Self::read_for(bytes, geometry, TraceOpening::Public)
    }
}

impl StaticWire for WhirCommitment {
    fn write(&self, out: &mut impl ByteSink) {
        self.write_canonical(out);
    }

    fn read(bytes: &[u8], geometry: StaticGeometry) -> Option<Self> {
        Self::decode(
            bytes,
            &Schedule::static_table(geometry).ok()?,
            ParameterSet::UNPREFIXED,
        )
    }
}

impl WhirOpeningProof {
    /// Decodes a trace opening with the public parameters read from its
    /// commitment.
    pub fn read_with_parameters(
        bytes: &[u8],
        geometry: BitsGeometry,
        parameters: ParameterSet,
    ) -> Option<Self> {
        Self::read_for(bytes, geometry, parameters, TraceOpening::Public)
    }

    /// Decodes a standalone opening of a root committed at
    /// `geometry` under `parameters`.
    pub fn read_for(
        bytes: &[u8],
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
    ) -> Option<Self> {
        Self::decode(
            bytes,
            &Self::standalone_schedule(geometry, parameters, opening)?,
            parameters,
        )
    }

    fn standalone_schedule(
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
    ) -> Option<Schedule> {
        if matches!(opening, TraceOpening::Committed { .. }) {
            return None;
        }
        TraceContext::for_opening(geometry, parameters, opening)
            .ok()
            .map(TraceContext::into_schedule)
    }

    pub(crate) fn validate(&self, schedule: &Schedule) -> Result<(), WhirError> {
        WhirCommitment::check_length(WhirPart::Levels, schedule.levels().len(), self.levels.len())?;
        validate_nonce(
            schedule.parameters().bridge_grind_bits,
            self.bridge_nonce,
            WhirPhase::Bridge,
            0,
            0,
        )?;
        for (i, (proof, level)) in self.levels.iter().zip(schedule.levels()).enumerate() {
            validate_rounds(level, &proof.rounds)?;
            WhirCommitment::check_length(WhirPart::Nonce, level.k, proof.round_nonces.len())?;
            for (j, (&bits, &nonce)) in level
                .fold_grind_bits
                .iter()
                .zip(&proof.round_nonces)
                .enumerate()
            {
                validate_nonce(bits, nonce, WhirPhase::Fold, i, j)?;
            }
            let batch_bits = i
                .checked_sub(1)
                .and_then(|previous| schedule.levels().get(previous))
                .and_then(|level| level.next_batch_grind_bits);
            validate_nonce(batch_bits, proof.batch_nonce, WhirPhase::Batch, i, 0)?;
            let is_last = i + 1 == schedule.levels().len();
            match &proof.message {
                WhirLevelMessage::Intermediate {
                    overflow, values, ..
                } if !is_last => {
                    validate_overflow(level, overflow)?;
                    WhirCommitment::check_length(
                        WhirPart::LaneValues,
                        schedule.samples_after(i),
                        values.len(),
                    )?;
                }
                WhirLevelMessage::Final { values, overflow } if is_last => {
                    validate_overflow(level, overflow)?;
                    WhirCommitment::check_length(
                        WhirPart::FinalValues,
                        Self::final_count(schedule).ok_or(WhirError::LengthOverflow {
                            part: WhirPart::FinalValues,
                        })?,
                        values.len(),
                    )?;
                }
                WhirLevelMessage::Intermediate { .. } | WhirLevelMessage::Final { .. } => {
                    return Err(WhirError::Shape {
                        part: WhirPart::Levels,
                        expected: usize::from(is_last),
                        actual: usize::from(matches!(
                            proof.message,
                            WhirLevelMessage::Final { .. }
                        )),
                    });
                }
            }
            validate_nonce(level.grind_bits, proof.nonce, WhirPhase::Positions, i, 0)?;
            if !proof.leaves.is_empty() {
                WhirCommitment::check_length(
                    WhirPart::Leaves,
                    level.leaf_bytes,
                    proof.leaves.width().saturating_mul(8),
                )?;
            }
        }
        WhirCommitment::check_length(WhirPart::Rounds, schedule.res(), self.closing_rounds.len())?;
        WhirCommitment::check_length(WhirPart::Nonce, schedule.res(), self.closing_nonces.len())?;
        for (j, (&bits, &nonce)) in schedule
            .parameters()
            .closing_grind_bits
            .iter()
            .zip(&self.closing_nonces)
            .enumerate()
        {
            validate_nonce(bits, nonce, WhirPhase::Closing, schedule.levels().len(), j)?;
        }
        Ok(())
    }

    // The fold and closing rounds partition all μ = t + 1 variables. The
    // wire writer uses this count to recover the public schedule.
    fn inferred_schedule(&self, opening: TraceOpening) -> Option<Schedule> {
        let mu = self
            .levels
            .iter()
            .try_fold(self.closing_rounds.len(), |sum, level| {
                sum.checked_add(level.rounds.len())
            })?;
        let geometry = BitsGeometry {
            log_rows: mu.checked_sub(1)?,
        };
        Self::standalone_schedule(geometry, self.parameters, opening)
    }

    pub(super) fn final_count(schedule: &Schedule) -> Option<usize> {
        1usize.checked_shl(u32::try_from(schedule.res()).ok()?)
    }

    pub(super) fn fixed_message_bytes(schedule: &Schedule, i: usize) -> Option<usize> {
        let overflow = 16usize.checked_mul(schedule.levels().get(i)?.overflow_len())?;
        if i.checked_add(1)? == schedule.levels().len() {
            checked_product(WhirPart::FinalValues, &[16, Self::final_count(schedule)?])
                .ok()?
                .checked_add(overflow)
        } else {
            Some(32 + overflow + 16 * schedule.samples_after(i))
        }
    }

    // No proof-owned allocation is reachable until this complete walk succeeds.
    pub(crate) fn first_pass(bytes: &[u8], schedule: &Schedule) -> Option<()> {
        let span = WhirOpeningSpan::read_prefix(bytes, schedule)?;
        (span.as_bytes().len() == bytes.len()).then_some(())
    }

    fn scan_body(mut reader: Reader<'_>, schedule: &Schedule) -> Option<usize> {
        for (i, level) in schedule.levels().iter().enumerate() {
            let batch_bits = i
                .checked_sub(1)
                .and_then(|previous| schedule.levels().get(previous))
                .and_then(|level| level.next_batch_grind_bits);
            let _ = reader.optional_nonce(batch_bits)?;
            for &bits in &level.fold_grind_bits {
                reader.skip(16 * level.kind.fold_form().slots())?;
                let _ = reader.optional_nonce(bits)?;
            }
            reader.skip(Self::fixed_message_bytes(schedule, i)?)?;
            if let Some(bits) = level.grind_bits {
                let _ = reader.nonce(bits)?;
            }
            let leaves = reader.count()?;
            let capacity = level.query_capacity()?;
            match level.queries {
                Queries::All if leaves != capacity => return None,
                Queries::Count(_) if leaves == 0 || leaves > capacity => return None,
                Queries::All | Queries::Count(_) => {}
            }
            if level.leaf_bytes == 0 || !level.leaf_bytes.is_multiple_of(size_of::<u64>()) {
                return None;
            }
            reader.skip(checked_product(WhirPart::Leaves, &[leaves, level.leaf_bytes]).ok()?)?;
            let digests = reader.count()?;
            match level.queries {
                Queries::All if digests != 0 => return None,
                Queries::Count(_) => {
                    if digests > checked_product(WhirPart::Digests, &[leaves, level.d]).ok()? {
                        return None;
                    }
                }
                Queries::All => {}
            }
            reader.skip(checked_product(WhirPart::Digests, &[32, digests]).ok()?)?;
        }
        for &bits in &schedule.parameters().closing_grind_bits {
            reader.skip(16 * FoldForm::Scalar.slots())?;
            let _ = reader.optional_nonce(bits)?;
        }
        Some(reader.offset)
    }

    pub(crate) fn decode(
        bytes: &[u8],
        schedule: &Schedule,
        parameters: ParameterSet,
    ) -> Option<Self> {
        Self::first_pass(bytes, schedule)?;
        let mut reader = Reader::new(bytes);
        let bridge_nonce = reader
            .optional_nonce(schedule.parameters().bridge_grind_bits)?
            .value();
        let mut levels = try_vec(WhirPart::Levels, schedule.levels().len()).ok()?;
        for (i, level) in schedule.levels().iter().enumerate() {
            let batch_bits = i
                .checked_sub(1)
                .and_then(|previous| schedule.levels().get(previous))
                .and_then(|level| level.next_batch_grind_bits);
            let batch_nonce = reader.optional_nonce(batch_bits)?.value();
            let form = level.kind.fold_form();
            let ParsedRounds {
                rounds,
                nonces: round_nonces,
            } = reader.rounds(&level.fold_grind_bits, |reader| reader.record(form))?;
            let message = if i + 1 == schedule.levels().len() {
                WhirLevelMessage::Final {
                    values: reader.elements(WhirPart::FinalValues, Self::final_count(schedule)?)?,
                    overflow: reader.elements(WhirPart::Overflow, level.overflow_len())?,
                }
            } else {
                WhirLevelMessage::Intermediate {
                    root: reader.digest()?,
                    overflow: reader.elements(WhirPart::Overflow, level.overflow_len())?,
                    values: reader.elements(WhirPart::LaneValues, schedule.samples_after(i))?,
                }
            };
            let nonce = match level.grind_bits {
                Some(bits) => Some(reader.nonce(bits)?),
                None => None,
            };
            let count = reader.count()?;
            let width = level.leaf_bytes >> 3;
            if width << 3 != level.leaf_bytes {
                return None;
            }
            let mut lanes = try_vec(WhirPart::Leaves, count.checked_mul(width)?).ok()?;
            extend_lanes(
                &mut lanes,
                reader.take(count.checked_mul(level.leaf_bytes)?)?,
                |[lane]| lane,
            );
            let leaves = Leaves::with_count(lanes, width, count)?;
            let count = reader.count()?;
            let mut digests = try_vec(WhirPart::Digests, count).ok()?;
            extend_lanes(
                &mut digests,
                reader.take(count.checked_mul(32)?)?,
                |lanes| lanes,
            );
            levels.push(WhirLevelProof {
                rounds,
                round_nonces,
                batch_nonce,
                message,
                nonce,
                leaves,
                digests,
            });
        }
        let ParsedRounds {
            rounds: closing_rounds,
            nonces: closing_nonces,
        } = reader.rounds(&schedule.parameters().closing_grind_bits, Reader::pair)?;
        Some(Self {
            parameters,
            bridge_nonce,
            levels,
            closing_rounds,
            closing_nonces,
        })
    }

    /// Decode an opening against an explicit test schedule, including the last fold of three.
    #[cfg(feature = "test-utils")]
    pub fn read_with_schedule(bytes: &[u8], schedule: &Schedule) -> Option<Self> {
        Self::decode(bytes, schedule, ParameterSet::UNPREFIXED)
    }
}

impl WhirOpeningProof {
    /// Checked encoding for synthetic schedules that carry no production certificate.
    #[cfg(feature = "test-utils")]
    pub fn write_for_schedule(
        &self,
        out: &mut Vec<u8>,
        schedule: &Schedule,
    ) -> Result<(), WhirError> {
        self.validate(schedule)?;
        self.write_with_schedule(out, Some(schedule));
        Ok(())
    }

    pub(crate) fn write_with_schedule(&self, out: &mut Vec<u8>, schedule: Option<&Schedule>) {
        let Some(schedule) = schedule else {
            return;
        };
        self.write_body(out, schedule, true);
    }

    pub(super) fn write_body(&self, out: &mut Vec<u8>, schedule: &Schedule, counted: bool) {
        write_nonce(
            out,
            schedule.parameters().bridge_grind_bits,
            self.bridge_nonce,
        );
        for (i, proof) in self.levels.iter().enumerate() {
            let Some(level) = schedule.levels().get(i) else {
                return;
            };
            let batch_bits = i
                .checked_sub(1)
                .and_then(|previous| schedule.levels().get(previous))
                .and_then(|level| level.next_batch_grind_bits);
            write_nonce(out, batch_bits, proof.batch_nonce);
            for ((round, &bits), &nonce) in proof
                .rounds
                .iter()
                .zip(&level.fold_grind_bits)
                .zip(&proof.round_nonces)
            {
                write_elements(out, round.values());
                write_nonce(out, bits, nonce);
            }
            match &proof.message {
                WhirLevelMessage::Intermediate {
                    root,
                    overflow,
                    values,
                } => {
                    out.extend_from_slice(root);
                    write_elements(out, overflow);
                    write_elements(out, values);
                }
                WhirLevelMessage::Final { values, overflow } => {
                    write_elements(out, values);
                    write_elements(out, overflow);
                }
            }
            write_nonce(out, level.grind_bits, proof.nonce);
            if counted {
                out.extend_from_slice(&(proof.leaves.len() as u32).to_le_bytes());
            }
            for lane in proof.leaves.lanes() {
                out.extend_from_slice(&lane.to_le_bytes());
            }
            if counted {
                out.extend_from_slice(&(proof.digests.len() as u32).to_le_bytes());
            }
            for lane in proof.digests.as_flattened() {
                out.extend_from_slice(&lane.to_le_bytes());
            }
        }
        for ((round, &bits), &nonce) in self
            .closing_rounds
            .iter()
            .zip(&schedule.parameters().closing_grind_bits)
            .zip(&self.closing_nonces)
        {
            write_elements(out, round);
            write_nonce(out, bits, nonce);
        }
    }
}

impl WhirOpeningProof {
    /// Encodes a standalone opening with its schedule's nonce bounds.
    pub fn write_for(&self, out: &mut Vec<u8>, opening: TraceOpening) {
        self.write_with_schedule(out, self.inferred_schedule(opening).as_ref());
    }
}

impl BitsWire for WhirOpeningProof {
    fn write(&self, out: &mut Vec<u8>) {
        self.write_for(out, TraceOpening::Public);
    }
    fn read(bytes: &[u8], geometry: BitsGeometry) -> Option<Self> {
        Self::read_with_parameters(bytes, geometry, ParameterSet::UNPREFIXED)
    }
}

/// Canonically framed WHIR opening bytes, with lengths and nonces checked
/// against the supplied schedule. Every 16-byte field encoding is valid in F128.
pub(crate) struct WhirOpeningSpan<'a> {
    bytes: &'a [u8],
}

impl<'a> WhirOpeningSpan<'a> {
    /// Reads just the opening. The caller checks EOF at its framing boundary.
    pub(crate) fn read_prefix(bytes: &'a [u8], schedule: &Schedule) -> Option<Self> {
        let mut reader = Reader::new(bytes);
        let _ = reader.optional_nonce(schedule.parameters().bridge_grind_bits)?;
        let length = WhirOpeningProof::scan_body(reader, schedule)?;
        Some(Self {
            bytes: bytes.get(..length)?,
        })
    }

    pub(crate) fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }
}

fn write_elements(out: &mut Vec<u8>, values: &[OpeningElement]) {
    for value in values {
        let mut bytes = [0; 16];
        value.to_bytes_le(&mut bytes);
        out.extend_from_slice(&bytes);
    }
}

fn write_nonce(out: &mut Vec<u8>, bits: Option<GrindBits>, nonce: Option<u32>) {
    if let Some((bits, nonce)) = bits.zip(nonce) {
        let _encoded = native_nonce::write(out, bits, nonce);
    }
}

/// Checks a level's round count and that every record has its kind's fold form.
pub(crate) fn validate_rounds(level: &Level, rounds: &[RoundRecord]) -> Result<(), WhirError> {
    WhirCommitment::check_length(WhirPart::Rounds, level.k, rounds.len())?;
    let form = level.kind.fold_form();
    match rounds.iter().find(|record| record.form() != form) {
        Some(record) => Err(WhirError::Shape {
            part: WhirPart::Rounds,
            expected: form.slots(),
            actual: record.form().slots(),
        }),
        None => Ok(()),
    }
}

/// Checks that the overflow holds the level's [`Level::overflow_len`] fields.
pub(crate) fn validate_overflow(
    level: &Level,
    overflow: &[OpeningElement],
) -> Result<(), WhirError> {
    WhirCommitment::check_length(WhirPart::Overflow, level.overflow_len(), overflow.len())
}

pub(crate) fn validate_nonce(
    bits: Option<GrindBits>,
    nonce: Option<u32>,
    phase: WhirPhase,
    level: usize,
    round: usize,
) -> Result<(), WhirError> {
    match (bits, nonce) {
        (None, None) => Ok(()),
        (Some(bits), Some(nonce)) if u64::from(nonce) < bits.nonce_bound() => Ok(()),
        _ => Err(WhirError::NonceShape {
            phase,
            level,
            round,
        }),
    }
}

pub(super) enum ParsedNonce {
    Absent,
    Present(u32),
}

impl ParsedNonce {
    pub(super) fn value(self) -> Option<u32> {
        match self {
            Self::Absent => None,
            Self::Present(nonce) => Some(nonce),
        }
    }
}

pub(super) struct ParsedRounds<R> {
    pub(super) rounds: Vec<R>,
    pub(super) nonces: Vec<Option<u32>>,
}

#[derive(Clone, Copy)]
pub(super) struct Reader<'a> {
    input: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self {
            input: bytes,
            offset: 0,
        }
    }

    pub(super) fn finished(&self) -> bool {
        self.offset == self.input.len()
    }

    pub(super) fn take(&mut self, length: usize) -> Option<&'a [u8]> {
        let end = self.offset.checked_add(length)?;
        let bytes = self.input.get(self.offset..end)?;
        self.offset = end;
        Some(bytes)
    }

    fn skip(&mut self, length: usize) -> Option<()> {
        let _ = self.take(length)?;
        Some(())
    }

    fn nonce(&mut self, bits: GrindBits) -> Option<u32> {
        native_nonce::read(self.input, &mut self.offset, bits)
    }

    pub(super) fn count(&mut self) -> Option<usize> {
        usize::try_from(u32::from_le_bytes(self.take(4)?.try_into().ok()?)).ok()
    }

    pub(super) fn digest(&mut self) -> Option<Digest> {
        self.take(32)?.try_into().ok()
    }

    fn element(&mut self) -> Option<OpeningElement> {
        OpeningElement::from_bytes_le_checked(self.take(16)?)
    }

    pub(super) fn elements(&mut self, part: WhirPart, count: usize) -> Option<Vec<OpeningElement>> {
        let mut values = try_vec(part, count).ok()?;
        extend_lanes(
            &mut values,
            self.take(count.checked_mul(16)?)?,
            |[low, high]| pack(low, high),
        );
        Some(values)
    }

    pub(super) fn optional_nonce(&mut self, bits: Option<GrindBits>) -> Option<ParsedNonce> {
        match bits {
            Some(bits) => Some(ParsedNonce::Present(self.nonce(bits)?)),
            None => Some(ParsedNonce::Absent),
        }
    }

    fn pair(&mut self) -> Option<[OpeningElement; 2]> {
        Some([self.element()?, self.element()?])
    }

    pub(super) fn record(&mut self, form: FoldForm) -> Option<RoundRecord> {
        Some(match form {
            FoldForm::Scalar => RoundRecord::Scalar(self.pair()?),
            FoldForm::Affine => RoundRecord::Affine([
                self.element()?,
                self.element()?,
                self.element()?,
                self.element()?,
            ]),
        })
    }

    /// Each round's record, then its nonce when the round is protected.
    pub(super) fn rounds<R>(
        &mut self,
        bits: &[Option<GrindBits>],
        mut record: impl FnMut(&mut Self) -> Option<R>,
    ) -> Option<ParsedRounds<R>> {
        let mut rounds = try_vec(WhirPart::Rounds, bits.len()).ok()?;
        let mut nonces = try_vec(WhirPart::Nonce, bits.len()).ok()?;
        for &bits in bits {
            rounds.push(record(self)?);
            nonces.push(self.optional_nonce(bits)?.value());
        }
        Some(ParsedRounds { rounds, nonces })
    }
}

#[cfg(test)]
impl WhirOpeningProof {
    pub(crate) fn write_snapshot(
        &self,
        out: &mut Vec<u8>,
        log_rows: usize,
    ) -> Result<(), WhirError> {
        let schedule = Schedule::snapshot(log_rows)?;
        self.validate(&schedule)?;
        self.write_body(out, &schedule, false);
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests assert checked fixture dimensions and successful decoding"
)]
mod tests;
