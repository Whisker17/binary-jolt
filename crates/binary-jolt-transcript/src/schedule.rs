//! Symbolic transcript operations for a batch and host replay of their results.
//!
//! Replay checks the received rounds against the running claims, reconstructs the
//! public transcript, and checks the final device sponge. A different polynomial
//! can satisfy the same endpoint sum and yield a self-consistent receipt. The
//! caller must check the final reduced claim against the relation at the returned
//! point and openings, and apply any hosted residual checks, before publishing.
//! Replay checks computed fields against a host evaluator and round wires against
//! the corresponding proof fields before using them.

mod execute;
mod output;
#[cfg(feature = "test-utils")]
pub use output::Item;
pub use output::Output;
#[cfg(feature = "schedule")]
mod extract;
#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests assert fixture geometry and successful operations"
)]
mod tests;

use std::ops::Range;

use jolt_field::{Zero, F128};
use jolt_transcript::{MAX_POW_BITS, TAG_BYTES};

use crate::PreparedPow;

pub use execute::{
    replay, replay_filtered, replay_stream, run_host, run_host_field, run_host_segment,
    run_host_stream, run_host_transcript, run_host_transcript_stream, Reduction,
};
#[cfg(feature = "schedule")]
pub use extract::{extract, ClaimChannels, ExtractionTranscript, ScheduleRecorder};

/// A contiguous range of field slots. Query indices use their raw field representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueRange {
    /// First slot.
    pub start: u32,
    /// Number of slots.
    pub len: u32,
}

impl ValueRange {
    const fn single(start: u32) -> Self {
        Self { start, len: 1 }
    }

    fn indices(self) -> Option<Range<usize>> {
        Some(self.start as usize..self.start.checked_add(self.len)? as usize)
    }

    fn validate(self, slots: u32) -> Result<(), Failure> {
        match self.indices() {
            Some(range) if range.end <= slots as usize => Ok(()),
            _ => Err(Failure::ValueRange(self)),
        }
    }
}

/// The transcript channel on which the protocol binds a field message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    /// Witness-dependent message through `PrivateChannel`.
    Private,
    /// Public message through `Transcript`.
    Public,
}

/// Where a scheduled field absorb gets its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldSource {
    /// Read initialized slots, such as inputs or previously drawn challenges.
    Slots,
    /// Ask the producer for the fields at this operation and write them to the slots.
    Computed,
}

/// Predicate applied to each draw of a filtered squeeze.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldPredicate {
    /// Accept `s` exactly when `s^(2^64) != s`.
    OutsideSubfield64,
}

/// The omitted coefficient and its relation to the running claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundForm {
    /// The wire is `[c0, c2, ...]`. The claim gives `c1 = claim + c2 + ...`.
    Plain {
        /// Degree bound and number of wire coefficients.
        degree: usize,
    },
    /// The quadratic cofactor wire is `[c1, c2]`. The running claim is
    /// the sum of the equality-weighted endpoints, so `c0 = claim + r * (c1 + c2)`,
    /// where `r` is the incoming equality coordinate. The round reduces to the
    /// cofactor evaluated at the challenge.
    EqualityFactored {
        /// Slot containing the incoming coordinate.
        coordinate: u32,
    },
}

impl RoundForm {
    fn wire_width(self) -> usize {
        match self {
            Self::Plain { degree } => degree,
            Self::EqualityFactored { .. } => 2,
        }
    }
}

/// How the coefficients on a round wire are bound to the transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundEncoding {
    /// One private message containing all wire coefficients.
    Private,
    /// A public word immediately before each public field coefficient.
    PublicWords {
        /// Word repeated for each coefficient.
        prefix: u64,
    },
}

/// One operation on the batch transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Absorb a raw fixed-width protocol tag produced by `protocol_tag`.
    Label(&'static [u8; TAG_BYTES]),
    /// Absorb all fields in the range as one message.
    Absorb {
        /// Message channel.
        channel: Channel,
        /// Slots to read or fill, in message order.
        values: ValueRange,
        /// Where the fields come from.
        source: FieldSource,
    },
    /// Absorb the fixed-width wire of a compressed sumcheck round.
    AbsorbRound {
        /// Round identifier passed to the round producer.
        round: u32,
        /// How the running claim determines the missing coefficient.
        form: RoundForm,
        /// How the wire is absorbed.
        encoding: RoundEncoding,
    },
    /// Absorb an unframed 32-byte digest.
    AbsorbDigest {
        /// Digest slot to read, or to fill from the producer if unset on the host.
        digest: u32,
    },
    /// Search or check a public proof-of-work nonce.
    Grind {
        /// Difficulty in bits. Zero leaves the transcript unchanged.
        bits: u32,
        /// Nonce slot in the backend's batch layout.
        nonce: u32,
    },
    /// Draw scalar challenges individually, in slot order.
    Squeeze {
        /// Slots to write. The first squeeze after a round writes one challenge.
        into: ValueRange,
    },
    /// Draw query indices with replacement.
    SqueezeIndices {
        /// Number of draws.
        count: u32,
        /// Low bits to keep in each little-endian query word.
        bits: u32,
        /// Start of the `count` destination slots.
        into: u32,
    },
    /// Start the tail of a sumcheck from the native claim bound by the exit absorb.
    /// The schedule emitter must preserve that slot's value between the absorb and restart.
    RestartClaim {
        /// Slot containing the native claim.
        from: u32,
    },
    /// Absorb a constant little-endian word.
    AbsorbWord(u64),
    /// Absorb a byte string with its length word and zero padding to the next word.
    AbsorbBytes(&'static [u8]),
    /// Draw fields until the first one matching the predicate.
    SqueezeFiltered {
        /// Slot for the accepted draw.
        into: u32,
        /// Acceptance predicate.
        predicate: FieldPredicate,
        /// Positive bound on the total number of draws, including the accepted draw.
        max_draws: u32,
    },
    /// Set the running claim without absorbing a message or recording a hosted exit.
    InitClaim {
        /// Field slot to read or fill.
        from: u32,
        /// Where the initial claim comes from.
        source: FieldSource,
    },
    /// Run a producer without changing the transcript, such as a query gather.
    /// Replay consumes no records for this operation.
    Compute {
        /// Task identifier passed to the producer.
        task: u32,
    },
}

/// The two slot ranges whose dot product initializes a binary-field sumcheck.
/// The executor reads them after the prologue, at the first round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchClaim {
    /// Member claims, in declaration order.
    pub inputs: ValueRange,
    /// Batching coefficients in the same order.
    pub coefficients: ValueRange,
}

/// A validated schedule. The protocol driver supplies the operations and slot layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    ops: Vec<Op>,
    values: u32,
    digests: u32,
    nonces: u32,
    claim: Option<BatchClaim>,
}

impl Schedule {
    /// Begin a schedule with the declared field, digest and nonce slot counts.
    pub fn builder(values: u32, digests: u32, nonces: u32) -> ScheduleBuilder {
        ScheduleBuilder(Self {
            ops: Vec::new(),
            values,
            digests,
            nonces,
            claim: None,
        })
    }

    /// Operations in execution order.
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// Declared field, digest and nonce slot counts, respectively.
    pub fn slot_counts(&self) -> (u32, u32, u32) {
        (self.values, self.digests, self.nonces)
    }

    /// Source of the initial claim for a schedule that contains sumcheck rounds.
    pub fn batch_claim(&self) -> Option<BatchClaim> {
        self.claim
    }
}

/// Validates operations before they can reach either executor.
pub struct ScheduleBuilder(Schedule);

impl ScheduleBuilder {
    /// Append an operation if its slots and widths fit the declared layout.
    pub fn push(&mut self, op: Op) -> Result<(), Error> {
        let schedule = &mut self.0;
        let check = match op {
            Op::Absorb { values, .. } | Op::Squeeze { into: values } => {
                values.validate(schedule.values)
            }
            Op::SqueezeIndices { count, bits, into } if bits <= u32::BITS => ValueRange {
                start: into,
                len: count,
            }
            .validate(schedule.values),
            Op::SqueezeIndices { .. } => Err(Failure::IndexWidth),
            Op::SqueezeFiltered { max_draws: 0, .. } => Err(Failure::DrawBound),
            Op::SqueezeFiltered { into, .. } => ValueRange::single(into).validate(schedule.values),
            Op::AbsorbRound {
                form: RoundForm::Plain { degree: 0 },
                ..
            } => Err(Failure::ZeroDegree),
            Op::AbsorbRound {
                form: RoundForm::EqualityFactored { coordinate },
                ..
            } => ValueRange::single(coordinate).validate(schedule.values),
            Op::AbsorbDigest { digest } if digest >= schedule.digests => {
                Err(Failure::DigestSlot(digest))
            }
            Op::Grind { nonce, .. } if nonce >= schedule.nonces => Err(Failure::NonceSlot(nonce)),
            Op::Grind { bits, .. } if bits > MAX_POW_BITS => Err(Failure::Difficulty),
            Op::RestartClaim { from } | Op::InitClaim { from, .. } => {
                ValueRange::single(from).validate(schedule.values)
            }
            Op::Label(_)
            | Op::AbsorbWord(_)
            | Op::AbsorbBytes(_)
            | Op::AbsorbRound { .. }
            | Op::AbsorbDigest { .. }
            | Op::Grind { .. }
            | Op::Compute { .. } => Ok(()),
        };
        check.map_err(|kind| Error::new(schedule.ops.len(), kind))?;
        schedule.ops.push(op);
        Ok(())
    }

    /// Finish the schedule. Round schedules require an initial claim and one
    /// scalar challenge between consecutive round messages and after the last one.
    pub fn build(mut self, claim: Option<BatchClaim>) -> Result<Schedule, Error> {
        let first_round = self
            .0
            .ops
            .iter()
            .position(|op| matches!(op, Op::AbsorbRound { .. }));
        let claim_index = first_round.unwrap_or(self.0.ops.len());
        if let Some(claim) = claim {
            if claim.inputs.len != claim.coefficients.len {
                return Err(Error::new(claim_index, Failure::ClaimShape));
            }
            for range in [claim.inputs, claim.coefficients] {
                range
                    .validate(self.0.values)
                    .map_err(|kind| Error::new(claim_index, kind))?;
            }
        }
        let mut has_claim = claim.is_some();
        let mut pending = None;
        for (i, op) in self.0.ops.iter().enumerate() {
            match *op {
                Op::AbsorbRound { .. } => {
                    if pending.is_some() {
                        return Err(Error::new(i, Failure::RoundChallenge));
                    }
                    if !has_claim {
                        return Err(Error::new(i, Failure::ClaimShape));
                    }
                    pending = Some(i);
                }
                Op::Squeeze { into } if into.len != 0 => {
                    if pending.take().is_some() && into.len != 1 {
                        return Err(Error::new(i, Failure::RoundChallenge));
                    }
                }
                Op::SqueezeFiltered { .. } => pending = None,
                Op::InitClaim { .. } => {
                    if pending.is_some() {
                        return Err(Error::new(i, Failure::RoundChallenge));
                    }
                    has_claim = true;
                }
                Op::RestartClaim { .. } => {
                    if pending.is_some() || first_round.is_none_or(|first| first >= i) {
                        return Err(Error::new(i, Failure::ClaimRestart));
                    }
                }
                Op::Label(_)
                | Op::AbsorbWord(_)
                | Op::AbsorbBytes(_)
                | Op::Absorb { .. }
                | Op::AbsorbDigest { .. }
                | Op::Grind { .. }
                | Op::Squeeze { .. }
                | Op::SqueezeIndices { .. }
                | Op::Compute { .. } => {}
            }
        }
        if let Some(i) = pending {
            return Err(Error::new(i, Failure::RoundChallenge));
        }
        self.0.claim = claim;
        Ok(self.0)
    }
}

/// Host inputs and the slots where execution writes its derived values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Values {
    fields: Vec<F128>,
    initialized: Vec<bool>,
    derived: Vec<ValueRange>,
    digests: Vec<Option<[u8; 32]>>,
}

impl Values {
    /// Set up slots in schedule order. `None` reserves an unset field slot.
    pub fn new(fields: impl IntoIterator<Item = Option<F128>>, digests: Vec<[u8; 32]>) -> Self {
        Self::with_digest_slots(fields, digests.into_iter().map(Some).collect())
    }

    /// Set up slots with space for digests that a host producer will compute.
    pub fn with_digest_slots(
        fields: impl IntoIterator<Item = Option<F128>>,
        digests: Vec<Option<[u8; 32]>>,
    ) -> Self {
        let (fields, initialized) = fields
            .into_iter()
            .map(|field| (field.unwrap_or_else(F128::zero), field.is_some()))
            .unzip();
        Self {
            fields,
            initialized,
            derived: Vec::new(),
            digests,
        }
    }

    /// Keep these batch claim slots for computation and receipt checks, but omit
    /// them from the clear transcript. The caller must establish that each slot
    /// is determined by the bound prefix. All slots are absorbed by default.
    pub fn mark_derived(&mut self, range: ValueRange) -> Result<(), Failure> {
        let indices = range.indices().ok_or(Failure::ValueRange(range))?;
        if indices.end > self.fields.len()
            || self
                .derived
                .last()
                .is_some_and(|previous| previous.start + previous.len > range.start)
        {
            return Err(Failure::ValueRange(range));
        }
        if range.len > 0 {
            self.derived.push(range);
        }
        Ok(())
    }

    /// Disjoint derived claim ranges in increasing slot order.
    pub fn derived_ranges(&self) -> &[ValueRange] {
        &self.derived
    }

    /// Read initialized field slots. Unset slots and invalid ranges return typed errors.
    pub fn read(&self, range: ValueRange) -> Result<&[F128], Failure> {
        let indices = range.indices().ok_or(Failure::ValueRange(range))?;
        let initialized = self
            .initialized
            .get(indices.clone())
            .ok_or(Failure::ValueRange(range))?;
        if initialized.contains(&false) {
            return Err(Failure::UnsetValue);
        }
        self.fields.get(indices).ok_or(Failure::ValueRange(range))
    }

    /// Read a single initialized field slot.
    pub fn read_field(&self, slot: u32) -> Result<F128, Failure> {
        self.read(ValueRange::single(slot))?
            .first()
            .copied()
            .ok_or(Failure::UnsetValue)
    }

    /// Read an initialized digest slot.
    pub fn read_digest(&self, slot: u32) -> Result<[u8; 32], Failure> {
        self.digests
            .get(slot as usize)
            .ok_or(Failure::DigestSlot(slot))?
            .ok_or(Failure::UnsetDigest(slot))
    }

    /// Number of digest slots, including unset slots.
    pub fn digest_count(&self) -> usize {
        self.digests.len()
    }
}

/// A compressed round with its independently computed omitted coefficient for the claim check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundMessage {
    /// Coefficients on the wire in the scheduled form, including any zero padding.
    pub compressed: Vec<F128>,
    /// The omitted coefficient from the computed polynomial. Only `compressed` is absorbed.
    pub omitted: F128,
}

/// Values available to a producer at its operation.
#[derive(Clone, Copy)]
pub struct ProducerInputs<'a> {
    /// Current slots, including fields filled earlier in the same operation.
    pub values: &'a Values,
    /// Completed transcript records, including values from slots that have been reused.
    pub recorded: Recorded<'a>,
}

/// The prover's computations at the operations that need them.
pub trait OpSink {
    /// Return the round's compressed coefficients and its actual omitted coefficient.
    /// The host pads plain rounds to the scheduled width. For an equality-factored
    /// round, the producer must return exactly two wire coefficients.
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure>;

    /// Supply one field when a computed absorb or claim initialization needs it.
    fn computed_field(&mut self, _slot: u32, _inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        Err(Failure::UnsetValue)
    }

    /// Supply the digest for an unset slot at its absorb.
    fn computed_digest(
        &mut self,
        slot: u32,
        _inputs: ProducerInputs<'_>,
    ) -> Result<[u8; 32], Failure> {
        Err(Failure::UnsetDigest(slot))
    }

    /// Supply a nonce for the zero-based schedule operation on the native host path.
    /// The executor checks a supplied nonce on the live transcript. Return
    /// `Ok(None)` to use the transcript's own search.
    fn grind_nonce(
        &mut self,
        _op_index: usize,
        _bits: u32,
        _pow: &PreparedPow,
    ) -> Result<Option<u64>, Failure> {
        Ok(None)
    }

    /// At a query draw the prover may reserve the exact Merkle gather spans.
    fn compute_stream(
        &mut self,
        task: u32,
        inputs: ProducerInputs<'_>,
        _out: &mut Output,
    ) -> Result<(), Failure> {
        self.compute(task, inputs)
    }

    /// Execute a task that emits no transcript message.
    fn compute(&mut self, _task: u32, _inputs: ProducerInputs<'_>) -> Result<(), Failure> {
        Err(Failure::Sink)
    }
}

/// A snapshot of the device's final public sponge.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EndState {
    /// Final lanes. At a full absorb rate, apply the pending permutation to a copy before
    /// exporting these lanes.
    pub lanes: [u64; 25],
    /// Next absorb byte on the live sponge, including the lazy full rate.
    pub absorb_pos: usize,
    /// Next squeeze byte on the live sponge, including the exhausted rate.
    pub squeeze_pos: usize,
}

/// Transcript outputs of a schedule. Each list follows operation order, even
/// when operations reuse a slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunRecords {
    /// One wire message per `AbsorbRound`, with plain rounds padded to their scheduled width.
    pub rounds: Vec<RoundMessage>,
    /// One entry per `Grind`, including `None` at zero difficulty.
    pub nonces: Vec<Option<u64>>,
    /// One entry per scalar draw (including filtered-out draws) or query index.
    pub squeezed: Vec<F128>,
    /// One digest per `AbsorbDigest`.
    pub digests: Vec<[u8; 32]>,
    /// One field per computed absorb or claim initialization slot, in operation order.
    pub computed: Vec<F128>,
    /// Every framing word absorbed by `AbsorbWord` or `RoundEncoding::PublicWords`.
    pub words: Vec<u64>,
}

/// The backend's transcript receipt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Run {
    /// Recorded transcript outputs.
    pub records: RunRecords,
    /// Snapshot of the actual sponge that the backend returns for continuation.
    pub end_state: EndState,
}

/// A view of receipt entries available to a host producer or replay evaluator.
#[derive(Clone, Copy, Debug)]
pub struct Recorded<'a> {
    /// Round messages already absorbed.
    pub rounds: &'a [RoundMessage],
    /// Completed public grinds.
    pub nonces: &'a [Option<u64>],
    /// Completed draws, including rejected filtered draws and query indices.
    pub squeezed: &'a [F128],
    /// Digests already absorbed.
    pub digests: &'a [[u8; 32]],
    /// Fields computed so far, including earlier fields in the same absorb.
    pub computed: &'a [F128],
    /// Framing words already absorbed.
    pub words: &'a [u64],
}

impl RunRecords {
    fn recorded(&self) -> Recorded<'_> {
        Recorded {
            rounds: &self.rounds,
            nonces: &self.nonces,
            squeezed: &self.squeezed,
            digests: &self.digests,
            computed: &self.computed,
            words: &self.words,
        }
    }
}

/// The two claims on either side of a hosted prefix exit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimExit {
    /// Number of point coordinates in the prefix.
    pub prefix_len: usize,
    /// Reduced claim immediately before the exit.
    pub prefix_claim: F128,
    /// Native claim read from the exit slot.
    pub native_claim: F128,
}

/// The host's final sumcheck reduction, for the caller's relation check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReducedClaim {
    /// Final running claim.
    pub value: F128,
    /// All round challenges in order, including those before hosted exits.
    pub point: Vec<F128>,
    /// The claims the caller uses for its hosted residual checks.
    pub exits: Vec<ClaimExit>,
}

/// A schedule or host execution failure at a zero-based operation index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error {
    /// The failing operation, or `ops.len()` for a check at the end of the schedule.
    pub op_index: usize,
    /// The failed check.
    pub kind: Failure,
}

impl Error {
    fn new(op_index: usize, kind: Failure) -> Self {
        Self { op_index, kind }
    }
}

/// A replay failure at the first operation that detects the discrepancy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mismatch(pub Error);

/// A duplex operation observed during extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscriptEffect {
    /// Absorbed bytes.
    Absorb,
    /// Squeezed bytes.
    Squeeze,
    /// Started a proof-of-work search.
    Grind,
}

/// The reason a schedule, host execution or replay failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// The range overflows or extends past the field table.
    ValueRange(ValueRange),
    /// Digest slot out of bounds.
    DigestSlot(u32),
    /// Nonce slot out of bounds.
    NonceSlot(u32),
    /// A compressed round has degree zero.
    ZeroDegree,
    /// A grind exceeds the transcript's supported difficulty.
    Difficulty,
    /// A query index is wider than its 32-bit word.
    IndexWidth,
    /// The round sequence lacks an unambiguous scalar challenge for a round.
    RoundChallenge,
    /// A claim restart precedes the first completed round or interrupts a pending round.
    ClaimRestart,
    /// The initial claim is missing or has unequal input and coefficient counts.
    ClaimShape,
    /// The supplied input tables differ in size from the declared layout.
    TableShape,
    /// An absorb or claim read needs an unset field slot.
    UnsetValue,
    /// The round producer could not produce a message.
    Sink,
    /// The compressed message has the wrong width.
    RoundWidth,
    /// The round's endpoints do not sum to the running claim.
    RoundSum,
    /// Public grinding failed or the transcript rejected the submitted nonce.
    Nonce,
    /// The transcript failed to draw a challenge.
    Challenge,
    /// A supplied digest differs from the host's digest.
    Digest,
    /// A submitted squeeze value differs from the host's draw.
    Squeeze,
    /// A run ends before a required record.
    MissingRecord,
    /// A run contains records beyond the last operation.
    ExtraRecord,
    /// The public sponge is outside the native word-aligned transcript layout.
    SnapshotAlignment,
    /// The final backend sponge differs from the replayed sponge.
    EndState,
    /// The dry run advanced the transcript outside a recorder call.
    Unrecorded(TranscriptEffect),
    /// A recorder call emitted effects that the batch operation cannot represent.
    RecorderEffects,
    /// The batch's `begin_batch` failed.
    BatchHead,
    /// The prelude, dummy round loop, or recorder finish failed.
    BatchProve,
    /// The returned prelude disagrees with the supplied degree schedule.
    BatchDegrees,
    /// The round width cannot be represented or allocated on the host.
    DegreeWidth,
    /// The field or round slot count exceeds the schedule layout.
    SlotOverflow,
    /// A filtered squeeze requires at least one allowed draw.
    DrawBound,
    /// All draws of a filtered squeeze failed the predicate.
    DrawExhausted,
    /// No digest is available for this slot.
    UnsetDigest(u32),
    /// A computed field differs from the host evaluator's result.
    ComputedValue,
    /// The backend absorbed a framing word different from the one scheduled.
    FramingWord,
    /// A round wire differs from the corresponding proof fields.
    RoundFields,
    /// The field-only runner encountered a scheduled grind.
    GrindUnavailable,
}
