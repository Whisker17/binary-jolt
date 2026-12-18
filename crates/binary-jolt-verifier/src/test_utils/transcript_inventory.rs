//! Observable duplex effects after recording starts, excluding session initialization.
//!
//! Events do not identify relation degrees, nonce ownership, setup/root/Merkle
//! hashes, or unrecorded backend operations. These measurements neither establish
//! a uniform certificate nor close the ordered-phase release condition.

use crate::bitz::piop::{self, IntegerLayout, PiopError};
use crate::bitz::plan::{PrimeSource, MAX_PRIME_PHASE_BLOCKS};
use crate::bitz::{prepared::ArithmeticShape, prime};
use crate::commitment::{BitsCommitmentScheme, BitsGeometry};
use crate::continuation::Role;
use crate::grinding::RoundBatch;
use crate::proof::{inspect, stream::Stream, Header, LinkPresence};
use crate::statement::CheckedInputs;
use crate::transcript::{BinaryJoltTranscript, RecordedTranscript};
use crate::whir::WhirBits;
use binary_jolt_integer::{Modulus, Residue};
use binary_jolt_transcript::LANE_RATE_BYTES;
use jolt_field::F128;
use jolt_transcript::{ChallengeCodec, KeepChallenges, ScriptedTranscript, TranscriptEvent};
use std::{cell::RefCell, error::Error, ops::Range};

use crate::admission::wire_bound::WireBoundError;

/// One maximal nonempty squeeze run, split only by nonempty absorption.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SqueezePhase {
    pub squeeze_calls: usize,
    pub squeeze_bytes: usize,
    pub field_draw_calls: usize,
    pub field_draws: usize,
    pub raw_squeeze_calls: usize,
    pub raw_squeeze_bytes: usize,
    pub preceding_absorb_calls: usize,
    pub preceding_absorb_bytes: usize,
}

/// Counts of recorded events, including trailing absorption with no later draw.
///
/// `absorb_bytes` is observed A after initialization; `phases.len()` is observed
/// K; `max_phase_blocks` is observed L. Raw draws include checks and query words
/// without identifying their owners. Field values are read only for their count.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DuplexEventInventory {
    pub phases: Vec<SqueezePhase>,
    pub absorb_calls: usize,
    pub absorb_bytes: usize,
    /// Sum of ceil(call bytes / `LANE_RATE_BYTES`), a conservative bound on permutations
    /// caused by recorded absorption calls. Excludes initialization and padding
    /// outside these calls; this is not an actual permutation counter.
    pub absorb_blocks: usize,
    pub squeeze_calls: usize,
    pub squeeze_bytes: usize,
    pub field_draw_calls: usize,
    pub field_draws: usize,
    pub raw_squeeze_calls: usize,
    pub raw_squeeze_bytes: usize,
    pub max_phase_bytes: usize,
    pub max_phase_blocks: usize,
    /// Sum of ceil(run bytes / lane rate) over the maximal squeeze runs.
    pub squeeze_blocks: usize,
}

impl DuplexEventInventory {
    /// Collects the events as recorded, without altering challenges or assigning
    /// costs to effects not represented in the log. Empty events are no-ops,
    /// matching LaneKeccak, so they neither start nor split a squeeze phase.
    pub fn from_events(events: &[TranscriptEvent<F128>]) -> Result<Self, WireBoundError> {
        Self::collect(events, |_, _| Ok(()))
    }

    pub(crate) fn from_prime_events(
        events: &[TranscriptEvent<Residue<'_>>],
    ) -> Result<Self, WireBoundError> {
        Self::collect(events, |_, _| Ok(()))
    }

    fn collect<F: ChallengeCodec>(
        events: &[TranscriptEvent<F>],
        mut on_phase: impl FnMut(&SqueezePhase, Range<usize>) -> Result<(), WireBoundError>,
    ) -> Result<Self, WireBoundError> {
        let mut inventory = Self::default();
        let mut phase: Option<SqueezePhase> = None;
        let mut pending_absorb_calls = 0;
        let mut pending_absorb_bytes = 0;
        let mut start = 0;
        for (index, event) in events.iter().enumerate() {
            match event {
                TranscriptEvent::Absorb(bytes) => {
                    if bytes.is_empty() {
                        continue;
                    }
                    if let Some(finished) = phase.take() {
                        on_phase(&finished, start..index)?;
                        inventory.include_phase(finished)?;
                        start = index;
                    }
                    add(&mut inventory.absorb_calls, 1)?;
                    add(&mut inventory.absorb_bytes, bytes.len())?;
                    add(&mut inventory.absorb_blocks, blocks(bytes.len())?)?;
                    add(&mut pending_absorb_calls, 1)?;
                    add(&mut pending_absorb_bytes, bytes.len())?;
                }
                TranscriptEvent::Squeeze(bytes) => {
                    if *bytes == 0 {
                        continue;
                    }
                    let current = phase.get_or_insert_with(|| SqueezePhase {
                        preceding_absorb_calls: std::mem::take(&mut pending_absorb_calls),
                        preceding_absorb_bytes: std::mem::take(&mut pending_absorb_bytes),
                        ..SqueezePhase::default()
                    });
                    add(&mut current.squeeze_calls, 1)?;
                    add(&mut current.squeeze_bytes, *bytes)?;
                    add(&mut current.raw_squeeze_calls, 1)?;
                    add(&mut current.raw_squeeze_bytes, *bytes)?;
                }
                TranscriptEvent::Challenges(values) => {
                    if values.is_empty() {
                        continue;
                    }
                    let bytes =
                        F::challenge_bytes(values.len()).ok_or(WireBoundError::CounterOverflow)?;
                    let current = phase.get_or_insert_with(|| SqueezePhase {
                        preceding_absorb_calls: std::mem::take(&mut pending_absorb_calls),
                        preceding_absorb_bytes: std::mem::take(&mut pending_absorb_bytes),
                        ..SqueezePhase::default()
                    });
                    add(&mut current.squeeze_calls, 1)?;
                    add(&mut current.squeeze_bytes, bytes)?;
                    add(&mut current.field_draw_calls, 1)?;
                    add(&mut current.field_draws, values.len())?;
                }
            }
        }
        if let Some(finished) = phase {
            on_phase(&finished, start..events.len())?;
            inventory.include_phase(finished)?;
        }
        Ok(inventory)
    }

    fn include_phase(&mut self, phase: SqueezePhase) -> Result<(), WireBoundError> {
        add(&mut self.squeeze_calls, phase.squeeze_calls)?;
        add(&mut self.squeeze_bytes, phase.squeeze_bytes)?;
        add(&mut self.field_draw_calls, phase.field_draw_calls)?;
        add(&mut self.field_draws, phase.field_draws)?;
        add(&mut self.raw_squeeze_calls, phase.raw_squeeze_calls)?;
        add(&mut self.raw_squeeze_bytes, phase.raw_squeeze_bytes)?;
        self.max_phase_bytes = self.max_phase_bytes.max(phase.squeeze_bytes);
        let phase_blocks = blocks(phase.squeeze_bytes)?;
        add(&mut self.squeeze_blocks, phase_blocks)?;
        self.max_phase_blocks = self.max_phase_blocks.max(phase_blocks);
        self.phases.push(phase);
        Ok(())
    }
}

std::thread_local! {
    static FAMILY_CLAIM_COUNTS: RefCell<Option<Vec<usize>>> = const { RefCell::new(None) };
}

pub(crate) fn record_family_claim_count(count: usize) {
    FAMILY_CLAIM_COUNTS.with_borrow_mut(|active| {
        if let Some(counts) = active {
            counts.push(count);
        }
    });
}

/// Returns the sizes of the verifier's family claim lists before drawing coefficients.
pub fn observe_family_claim_counts<T, E>(
    verify: impl FnOnce() -> Result<T, E>,
) -> Result<(T, Vec<usize>), E> {
    struct Restore(Option<Vec<usize>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = FAMILY_CLAIM_COUNTS.replace(self.0.take());
        }
    }
    let _restore = Restore(FAMILY_CLAIM_COUNTS.replace(Some(Vec::new())));
    let verified = verify()?;
    Ok((verified, FAMILY_CLAIM_COUNTS.take().unwrap_or_default()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotFace {
    Input,
    Output,
}

/// Component measurements for one accepted WHIR proof. The native sections
/// retain the recorder's counts. Fq sections account for the skipped query.
#[derive(Default)]
pub struct MixedPhaseInventory {
    pub recorded: DuplexEventInventory,
    pub before_prime: DuplexEventInventory,
    pub prime: DuplexEventInventory,
    pub fq_outer: DuplexEventInventory,
    pub fq_inner: DuplexEventInventory,
    pub after_prime: DuplexEventInventory,
    pub prime_source: Option<PrimeSource>,
    pub growth: Option<SqueezePhase>,
    pub snapshots: Vec<(SnapshotFace, SqueezePhase)>,
    pub family_coefficients: Option<SqueezePhase>,
    ports: Vec<SqueezePhase>,
    other: DuplexEventInventory,
    other_max_events: Range<usize>,
}

type QueryEntry = (usize, u128);

type PrimeQuery<'a, 'wire> = (&'a ArithmeticShape, Stream<'wire>, bool);

/// The private query follows the trace commitment and optional prime nonce.
pub(super) fn prime_query<'a, 'wire, S: BitsCommitmentScheme>(
    checked: &'a CheckedInputs<'_, S>,
    header: &Header<'wire>,
) -> Result<Option<PrimeQuery<'a, 'wire>>, Box<dyn Error>> {
    let configuration = checked.layout().configuration();
    let joint = configuration.xbigint();
    let shape = if joint {
        checked.bigint_arithmetic()
    } else if configuration.m() {
        checked.prepared_integer()?.arithmetic()
    } else {
        None
    };
    let Some(shape) = shape else { return Ok(None) };
    let mut stream = header.stream();
    let _commitment = S::read_stream_commitment(
        &mut stream,
        BitsGeometry {
            log_rows: checked.families().placement().log_rows(),
        },
        checked.trace_opening(),
        header.parameter_set(),
    )?;
    let _nonce = stream.nonce(prime::projection_bits(shape.plan().schedule.prime)?)?;
    Ok(Some((shape, stream, joint)))
}

pub(crate) fn replay_prime_query<R>(
    recorded: &RecordedTranscript,
    (end, q): QueryEntry,
    layout: &IntegerLayout,
    mut stream: Stream<'_>,
    joint: bool,
    inspect: impl for<'id> FnOnce(
        ScriptedTranscript<BinaryJoltTranscript, Residue<'id>, KeepChallenges>,
    ) -> Result<R, Box<dyn Error>>,
) -> Result<R, Box<dyn Error>> {
    if recorded.initialization_bytes().is_none() {
        return Err("Fq replay requires a verifier session recording".into());
    }
    if end > recorded.events().len() {
        return Err("Fq entry past end of recording".into());
    }
    let native = recorded.inner_at(end);
    let modulus = Modulus::new(q)?;
    modulus.with_lease(|fq| {
        if !joint && layout.is_bigint() {
            return Err(PiopError::Wire.into());
        }
        let mut transcript = ScriptedTranscript::scripted_by(native, KeepChallenges);
        drop(piop::verify_stream(
            &fq,
            layout,
            &mut stream,
            &mut transcript,
        )?);
        inspect(transcript)
    })?
}

impl MixedPhaseInventory {
    /// Classifies an accepted verifier recording, replaying only its private
    /// query from the recorded Fq entry. Use the checked inputs and proof
    /// that produced the recording.
    pub fn from_recorded(
        recorded: &RecordedTranscript,
        checked: &CheckedInputs<'_, WhirBits>,
        proof: &[u8],
    ) -> Result<Self, Box<dyn Error>> {
        let header = inspect(proof, checked.preprocessing(), checked.statement())?;
        let query = prime_query(checked, &header)?;
        let prime_source = query
            .as_ref()
            .map(|(shape, _, _)| shape.plan().schedule.prime);
        let modulus = recorded.script().integer_query.get().copied();
        let sampler = if let Some((close, _)) = modulus {
            if close > recorded.events().len() {
                return Err("prime sampler past end of recording".into());
            }
            let samples = recorded
                .draws()
                .iter()
                .rev()
                .skip_while(|draw| draw.event >= close)
                .take_while(|draw| draw.caller.file().ends_with("bitz/prime/sampler.rs"))
                .count();
            let source = prime_source.ok_or("missing prime plan")?;
            if (samples != 0) != matches!(source, PrimeSource::Sampled { .. }) {
                return Err("prime draws disagree with the source".into());
            }
            let nonce = usize::from(prime::projection_bits(source)?.is_some());
            let start = close
                .checked_sub(samples + 2 * nonce)
                .ok_or("short prime recording")?;
            Some(start..close)
        } else {
            None
        };
        let mut inventory =
            Self::classify_events(recorded.events(), sampler, checked.role(), |index| {
                let draws = recorded.draws();
                draws
                    .binary_search_by_key(&index, |draw| draw.event)
                    .ok()
                    .and_then(|at| draws.get(at))
                    .map_or("", |draw| draw.caller.file())
            })?;
        inventory.prime_source = prime_source;
        match (query, modulus) {
            (Some((shape, stream, joint)), Some(modulus)) => {
                let layout = &shape.layout;
                (inventory.fq_outer, inventory.fq_inner) =
                    replay_prime_query(recorded, modulus, layout, stream, joint, |transcript| {
                        let events = transcript
                            .events()
                            .iter()
                            .map(|event| {
                                Ok(match event {
                                    TranscriptEvent::Absorb(bytes) => {
                                        TranscriptEvent::Absorb(bytes.clone())
                                    }
                                    TranscriptEvent::Squeeze(bytes) => {
                                        TranscriptEvent::Squeeze(*bytes)
                                    }
                                    TranscriptEvent::Challenges(values) => {
                                        TranscriptEvent::Squeeze(
                                            Residue::challenge_bytes(values.len())
                                                .ok_or(WireBoundError::CounterOverflow)?,
                                        )
                                    }
                                })
                            })
                            .collect::<Result<Vec<_>, WireBoundError>>()?;
                        Self::classify_query_events(&events, layout)
                    })?;
                if inventory.fq_outer.phases.is_empty() != (layout.outer_draw_loss() == 0)
                    || inventory.fq_inner.phases.is_empty()
                {
                    return Err("unexpected Fq squeeze presence".into());
                }
            }
            (None, None) => {}
            _ => return Err("integer plan, proof and recording disagree".into()),
        }
        Ok(inventory)
    }

    fn classify_events(
        events: &[TranscriptEvent<F128>],
        sampler: Option<Range<usize>>,
        role: Role,
        caller: impl Fn(usize) -> &'static str,
    ) -> Result<Self, WireBoundError> {
        let mut inventory = Self {
            recorded: DuplexEventInventory::from_events(events)?,
            ..Self::default()
        };
        let mut native = |events: &[TranscriptEvent<F128>], offset: usize| {
            DuplexEventInventory::collect(events, |phase, span| {
                let indices = (offset + span.start)..(offset + span.end);
                let has =
                    |suffix: &str| indices.clone().any(|index| caller(index).ends_with(suffix));
                if has("stages/reduce/cycles/family/hosted.rs") {
                    inventory.family_coefficients = Some(phase.clone());
                } else if has("stages/reduce/cycles/columns.rs") && phase.field_draws > 1 {
                    inventory.growth = Some(phase.clone());
                } else if has("stages/reduce/ports/batch/draws.rs") {
                    inventory.ports.push(phase.clone());
                } else if indices.clone().any(|index| {
                    caller(index).ends_with("/continuation.rs")
                        && matches!(events.get(index - offset), Some(TranscriptEvent::Challenges(v)) if v.len() == 8)
                }) {
                    let face = if role.has_input() && inventory.snapshots.is_empty() {
                        SnapshotFace::Input
                    } else {
                        SnapshotFace::Output
                    };
                    inventory.snapshots.push((face, phase.clone()));
                } else {
                    if phase.squeeze_bytes > inventory.other.max_phase_bytes {
                        inventory.other_max_events = indices;
                    }
                    inventory.other.include_phase(phase.clone())?;
                }
                Ok(())
            })
        };
        if let Some(range) = sampler {
            let (before, rest) = events.split_at(range.start);
            let (prime, after) = rest.split_at(range.len());
            inventory.before_prime = native(before, 0)?;
            inventory.prime = DuplexEventInventory::from_events(prime)?;
            inventory.after_prime = native(after, range.end)?;
        } else {
            inventory.before_prime = native(events, 0)?;
        }
        Ok(inventory)
    }

    fn classify_query_events(
        events: &[TranscriptEvent<F128>],
        layout: &IntegerLayout,
    ) -> Result<(DuplexEventInventory, DuplexEventInventory), Box<dyn Error>> {
        let split = outer_terminal(events, layout)?;
        let (outer, inner) = events.split_at(split);
        Ok((
            DuplexEventInventory::from_events(outer)?,
            DuplexEventInventory::from_events(inner)?,
        ))
    }

    /// Checks the component bounds on the production block fixtures and reports
    /// the measured phase count and absorbed bytes, including initialization and Fq.
    #[expect(
        clippy::unwrap_used,
        clippy::print_stdout,
        reason = "accepted proof fixtures record their bounds and phase maxima"
    )]
    pub fn assert_production_block_bounds(
        &self,
        recorded: &RecordedTranscript,
        checked: &CheckedInputs<'_, WhirBits>,
        proof: &[u8],
        family_claim_counts: Vec<usize>,
    ) {
        let role = checked.role();
        let sampled = matches!(self.prime_source, Some(PrimeSource::Sampled { .. }));
        assert!(self.prime_source.is_some(), "{role:?} has no prime plan");
        assert_eq!(self.prime.phases.len(), usize::from(sampled), "{role:?}");
        assert_eq!(
            self.recorded.phases.len(),
            self.before_prime.phases.len()
                + self.prime.phases.len()
                + self.after_prime.phases.len()
        );
        for (label, component, bytes, blocks) in [
            (
                "prime",
                &self.prime,
                316_616,
                MAX_PRIME_PHASE_BLOCKS as usize,
            ),
            ("Fq outer", &self.fq_outer, 1_568, 13),
            ("Fq inner", &self.fq_inner, 488, 4),
        ] {
            assert!(
                component.max_phase_bytes <= bytes && component.max_phase_blocks <= blocks,
                "{role:?} {label} exceeded {bytes} bytes / {blocks} blocks: {component:?}"
            );
        }
        assert_eq!(
            self.growth.is_some(),
            !checked.hosting().unwrap().columns().is_empty(),
            "{role:?}"
        );
        if let Some(growth) = &self.growth {
            assert_eq!(growth.squeeze_bytes, 4_112, "{role:?} growth");
            assert_eq!(growth.squeeze_bytes.div_ceil(LANE_RATE_BYTES), 33);
        }
        let [family_claims] = <[usize; 1]>::try_from(family_claim_counts).unwrap();
        let family = self.family_coefficients.as_ref().unwrap();
        // Each family tensor claim adds one gamma draw, so this phase has no
        // fixed cap. The native draws are five BitsReduction scalars plus
        // increment and bridge, the straddle vector,
        // two RamRaProduct scalars and one coefficient per ChunkMirror chunk.
        let links = LinkPresence::of_families(checked.families());
        let straddle_draws = usize::from(links.straddle.contains(&true));
        let static_point = if checked.preprocessing().key().is_some() {
            8
        } else {
            0
        };
        // With no intervening claim, the four native and one family batching
        // coefficients extend the same squeeze.
        let hosting = checked.hosting().unwrap();
        let family_draws = 4
            + hosting.members(RoundBatch::Reduction).count()
            + family_claims
            + static_point
            + (5 + usize::from(checked.port_links().inc_owner(links).is_some()) + 1)
            + straddle_draws
            + 2
            + checked.layout().certified_chunks().count();
        assert_eq!(
            family.squeeze_bytes,
            16 * family_draws,
            "{role:?} family coefficients"
        );
        let family_bytes = family.squeeze_bytes;
        let family_blocks = family_bytes.div_ceil(LANE_RATE_BYTES);
        let faces = [
            (role.has_input(), SnapshotFace::Input),
            (role.has_output(), SnapshotFace::Output),
        ];
        assert!(self.snapshots.iter().map(|(tag, _)| *tag).eq(faces
            .into_iter()
            .filter_map(|(present, tag)| present.then_some(tag))));
        for (tag, phase) in &self.snapshots {
            assert!(
                (128..=32 * LANE_RATE_BYTES).contains(&phase.squeeze_bytes),
                "{role:?} {tag:?}: {phase:?}"
            );
        }
        let parameters = checked.port_families().schedule().parameters;
        assert_eq!(self.ports.len(), usize::from(parameters != 0));
        if let Some(ports) = self.ports.first() {
            let mixing = 1 + hosting.members(RoundBatch::Bytecode).count();
            assert_eq!(
                ports.field_draws,
                parameters + mixing,
                "{role:?} port parameters and mixing"
            );
            assert!(matches!(ports.raw_squeeze_bytes, 0 | 8));
        }
        // The 32-block limit for other phases is a fixture observation.
        let events = recorded.events();
        assert!(
            self.other.max_phase_blocks <= 32,
            "{role:?} other phase used {} blocks, events {:?}, field draw sites {:?}, grind sites {:?}",
            self.other.max_phase_blocks,
            events.get(self.other_max_events.clone()),
            recorded
                .draws()
                .iter()
                .filter(|draw| self.other_max_events.contains(&draw.event))
                .collect::<Vec<_>>(),
            recorded
                .grinds()
                .iter()
                .filter(|grind| self.other_max_events.contains(&grind.event))
                .collect::<Vec<_>>(),
        );

        let device = &checked.statement().device;
        let padded_io = 8 * (device.inputs.len().div_ceil(8) + device.outputs.len().div_ceil(8));
        let record_words = checked.records().unwrap().statement_words().count();
        let role_bytes = match role {
            Role::Single => 0,
            Role::First => 648,
            Role::Middle => 1_232,
            Role::Last => 632,
        };
        let statement = recorded.initialization_bytes().unwrap();
        let statement_cap = 280 + padded_io + 8 * record_words + role_bytes;
        let root = inspect(proof, checked.preprocessing(), checked.statement())
            .unwrap()
            .stream()
            .digest()
            .unwrap();
        let pre_root = events
            .split(
                |event| matches!(event, TranscriptEvent::Absorb(bytes) if bytes.as_slice() == root),
            )
            .next()
            .unwrap();
        assert!(pre_root.len() < events.len(), "{role:?} trace root missing");
        // The common digest and padded advice identity immediately precede the root.
        let (placement, advice) = pre_root.split_at(pre_root.len().checked_sub(2).unwrap());
        assert!(
            matches!(advice, [TranscriptEvent::Absorb(digest), TranscriptEvent::Absorb(identity)]
            if digest.len() == 32 && !identity.is_empty())
        );
        let placement = DuplexEventInventory::from_events(placement).unwrap();
        let advice = DuplexEventInventory::from_events(advice).unwrap();
        assert!(placement.phases.is_empty() && advice.phases.is_empty());
        assert!(
            statement <= statement_cap,
            "{role:?} statement {statement} > {statement_cap}"
        );
        assert!(
            placement.absorb_bytes <= 160,
            "{role:?} placement {placement:?}"
        );
        assert!(advice.absorb_bytes <= 136, "{role:?} advice {advice:?}");

        let measure = |inventory: &DuplexEventInventory| {
            (
                inventory.max_phase_bytes,
                inventory.max_phase_blocks,
                inventory.phases.len(),
            )
        };
        let growth = self.growth.as_ref().map(|phase| {
            (
                phase.squeeze_bytes,
                phase.squeeze_bytes.div_ceil(LANE_RATE_BYTES),
                1,
            )
        });
        let snapshots: Vec<_> = self
            .snapshots
            .iter()
            .map(|(tag, phase)| {
                (
                    tag,
                    phase.squeeze_bytes,
                    phase.squeeze_bytes.div_ceil(LANE_RATE_BYTES),
                )
            })
            .collect();
        let K =
            self.recorded.phases.len() + self.fq_outer.phases.len() + self.fq_inner.phases.len();
        let A = statement
            + self.recorded.absorb_bytes
            + self.fq_outer.absorb_bytes
            + self.fq_inner.absorb_bytes;
        println!(
            "mixed {role:?} prime={:?} fq_outer={:?} fq_inner={:?} growth={growth:?} family=({family_claims}, {family_bytes}, {family_blocks}) other={:?} snapshots={snapshots:?} K={K} A={A} statement={statement}/{statement_cap} placement={} advice={}",
            measure(&self.prime),
            measure(&self.fq_outer),
            measure(&self.fq_inner),
            measure(&self.other),
            placement.absorb_bytes,
            advice.absorb_bytes,
        );
    }
}

/// The 3E terminal message separates the Fq zerocheck from the bit query.
/// No round message (two residues), final residue or nonce can have that width.
pub(super) fn outer_terminal<F>(
    events: &[TranscriptEvent<F>],
    layout: &IntegerLayout,
) -> Result<usize, Box<dyn Error>> {
    let claims = 3 * layout.equation_slots() * 16;
    let mut ends = events.iter().enumerate().filter_map(|(i, event)| {
        matches!(event, TranscriptEvent::Absorb(bytes)
            if bytes.len() == claims)
        .then_some(i + 1)
    });
    let end = ends.next().ok_or("missing Fq terminal claims")?;
    if ends.next().is_some() {
        return Err("duplicate Fq terminal claims".into());
    }
    Ok(end)
}

fn add(counter: &mut usize, amount: usize) -> Result<(), WireBoundError> {
    *counter = counter
        .checked_add(amount)
        .ok_or(WireBoundError::CounterOverflow)?;
    Ok(())
}

fn blocks(bytes: usize) -> Result<usize, WireBoundError> {
    (bytes / LANE_RATE_BYTES)
        .checked_add(usize::from(!bytes.is_multiple_of(LANE_RATE_BYTES)))
        .ok_or(WireBoundError::CounterOverflow)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "literal event vectors must collect")]

    use super::*;
    use crate::bitz::plan::{BUDGETED_PRIME_RAW_DRAWS, SQUEEZE_BYTES};
    use crate::transcript::recorded_fixture;
    use crate::whir::challenge::draw_positions;
    use crate::whir::params::{LevelKind, Queries, Schedule};
    use binary_jolt_arith::integer::MOpcode;
    use jolt_field::Zero;

    // keep: (d) the sampler's wire allowance pins the permutation coefficient
    #[test]
    fn prime_phase_cap_is_derived_from_the_sampler_constants() {
        assert_eq!(SQUEEZE_BYTES, 16);
        let bytes = 8 + u64::from(BUDGETED_PRIME_RAW_DRAWS) * SQUEEZE_BYTES;
        let blocks = bytes.div_ceil(LANE_RATE_BYTES as u64);
        assert_eq!(bytes, 316_616);
        assert_eq!(blocks, 2_474);
        assert_eq!(MAX_PRIME_PHASE_BLOCKS, blocks);
        assert_eq!(2 * blocks.pow(2), 12_241_352);
    }

    // keep: (d) all certified snapshot schedules fit the s=12 position allowance
    #[test]
    fn snapshot_certificate_phases_peak_at_s12() {
        let mut peak = 0;
        let mut peak_rows = Vec::new();
        let assert_one_block = |fields, grind| {
            let bytes = F128::challenge_bytes(fields).unwrap() + if grind { 8 } else { 0 };
            assert!(bytes <= LANE_RATE_BYTES);
        };
        for s in 3..=29 {
            let schedule = Schedule::snapshot(s).unwrap();
            let levels = schedule.levels();
            let johnson_entry = levels.first().unwrap().kind == LevelKind::Johnson;
            assert_one_block(
                if johnson_entry { 4 } else { 2 },
                schedule.parameters().bridge_grind_bits.is_some(),
            );
            if !johnson_entry {
                assert_one_block(1, false);
            }
            assert_one_block(schedule.commit_samples(), false);
            for (index, level) in levels.iter().enumerate() {
                let mut transcript = recorded_fixture(b"snapshot-position-inventory");
                drop(draw_positions(&mut transcript, level).unwrap());
                let draws = DuplexEventInventory::from_events(transcript.events()).unwrap();
                match level.queries {
                    Queries::All => {
                        assert_eq!(level.kind, LevelKind::Exact, "s={s}, level={index}");
                        assert!(level.grind_bits.is_none());
                        assert_eq!(draws.phases, Vec::<SqueezePhase>::new());
                    }
                    Queries::Count(count) => {
                        assert_eq!(level.kind, LevelKind::Johnson, "s={s}, level={index}");
                        assert!(level.grind_bits.unwrap().get() > 0);
                        assert_eq!(draws.phases.len(), 1);
                        // draw_positions requests four bytes per query. The
                        // commitment byte helper rounds up to whole F128 draws.
                        let requested_bytes = 4 * count as usize;
                        let position_bytes = draws.max_phase_bytes + 8;
                        assert_eq!(position_bytes, 8 + 16 * requested_bytes.div_ceil(16));
                        if position_bytes > peak {
                            peak = position_bytes;
                            peak_rows.clear();
                        }
                        if position_bytes == peak && peak_rows.last() != Some(&s) {
                            peak_rows.push(s);
                        }
                    }
                }
                for bits in &level.fold_grind_bits {
                    assert_one_block(level.kind.fold_form().slots(), bits.is_some());
                }
                assert_one_block(schedule.samples_after(index), false);
                if let Some(next) = levels.get(index + 1) {
                    let grind = level.next_batch_grind_bits.is_some();
                    if level.kind == LevelKind::Johnson {
                        assert!(
                            grind,
                            "s={s}, level={index} must separate positions from batching"
                        );
                    }
                    assert_one_block(
                        if next.kind == LevelKind::Johnson {
                            2
                        } else {
                            1
                        },
                        grind,
                    );
                }
            }
            for bits in &schedule.parameters().closing_grind_bits {
                assert_one_block(1, bits.is_some());
            }
        }
        assert_eq!(peak, 1_016);
        assert_eq!(peak.div_ceil(LANE_RATE_BYTES), 8);
        assert_eq!(peak_rows, [12]);
    }

    // keep: (a) recorded draw sites classify runs without treating empty events as boundaries
    #[test]
    fn mixed_phase_inventory_classifies_each_component() {
        let events = [
            TranscriptEvent::Challenges(vec![F128::zero(); 128]),
            TranscriptEvent::Absorb(vec![]),
            TranscriptEvent::Challenges(vec![F128::zero(); 129]),
            TranscriptEvent::Absorb(vec![0; 8]),
            TranscriptEvent::Squeeze(8),
            TranscriptEvent::Squeeze(16),
            TranscriptEvent::Challenges(vec![]),
            TranscriptEvent::Squeeze(0),
            TranscriptEvent::Squeeze(16),
            TranscriptEvent::Absorb(vec![0; 32]),
            TranscriptEvent::Challenges(vec![F128::zero()]),
            TranscriptEvent::Absorb(vec![0; 4_096]),
            TranscriptEvent::Challenges(vec![F128::zero(); 8]),
            TranscriptEvent::Absorb(vec![]),
            TranscriptEvent::Challenges(vec![F128::zero(); 2]),
            TranscriptEvent::Absorb(vec![0; 16]),
            TranscriptEvent::Challenges(vec![F128::zero(); 3]),
        ];
        let inventory =
            MixedPhaseInventory::classify_events(&events, Some(3..9), Role::First, |i| match i {
                0 | 2 => "stages/reduce/cycles/columns.rs",
                12 => "src/continuation.rs",
                16 => "stages/reduce/cycles/family/hosted.rs",
                _ => "",
            })
            .unwrap();
        assert_eq!(inventory.recorded.phases.len(), 5);
        assert_eq!(inventory.before_prime.phases.len(), 1);
        assert_eq!(inventory.before_prime.max_phase_blocks, 33);
        assert_eq!(inventory.growth.unwrap().squeeze_bytes, 4_112);
        assert_eq!(inventory.prime.phases.len(), 1);
        assert_eq!(inventory.prime.max_phase_bytes, 40);
        assert_eq!(inventory.after_prime.phases.len(), 3);
        assert_eq!(inventory.family_coefficients.unwrap().squeeze_bytes, 48);
        assert_eq!(inventory.other.phases.len(), 1);
        assert_eq!(inventory.other.max_phase_bytes, 16);
        assert_eq!(inventory.snapshots.len(), 1);
        let (face, snapshot) = inventory.snapshots.first().unwrap();
        assert_eq!(*face, SnapshotFace::Output);
        assert_eq!(snapshot.squeeze_bytes, 160);
    }

    // keep: (d) the Fq terminal must have exactly three residues per equation
    #[test]
    fn fq_terminal_with_trailing_bytes_is_rejected() {
        let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
        let layout = IntegerLayout::new(&counts).unwrap();
        assert_eq!(layout.shared_width(), None);
        let mut claims = vec![0; 3 * layout.equation_slots() * 16];
        let events = [TranscriptEvent::Absorb(claims.clone())];
        assert!(MixedPhaseInventory::classify_query_events(&events, &layout).is_ok());
        claims.extend([0; 8]);
        let events = [TranscriptEvent::Absorb(claims)];
        assert!(MixedPhaseInventory::classify_query_events(&events, &layout).is_err());
    }

    // keep: (a) empty transcript events preserve mixed squeeze phases
    #[test]
    fn empty_events_do_not_split_mixed_raw_and_field_draws() {
        let inventory = DuplexEventInventory::from_events(&[
            TranscriptEvent::Absorb(vec![1; 8]),
            TranscriptEvent::Absorb(vec![2; 16]),
            TranscriptEvent::Challenges(vec![F128::zero(); 2]),
            TranscriptEvent::Absorb(vec![]),
            TranscriptEvent::Squeeze(0),
            TranscriptEvent::Challenges(vec![]),
            TranscriptEvent::Squeeze(8),
            TranscriptEvent::Challenges(vec![F128::zero()]),
            TranscriptEvent::Absorb(vec![3; 8]),
            TranscriptEvent::Squeeze(LANE_RATE_BYTES),
            TranscriptEvent::Absorb(vec![4; LANE_RATE_BYTES + 1]),
        ])
        .unwrap();
        assert_eq!(
            inventory,
            DuplexEventInventory {
                phases: vec![
                    SqueezePhase {
                        squeeze_calls: 3,
                        squeeze_bytes: 56,
                        field_draw_calls: 2,
                        field_draws: 3,
                        raw_squeeze_calls: 1,
                        raw_squeeze_bytes: 8,
                        preceding_absorb_calls: 2,
                        preceding_absorb_bytes: 24,
                    },
                    SqueezePhase {
                        squeeze_calls: 1,
                        squeeze_bytes: LANE_RATE_BYTES,
                        raw_squeeze_calls: 1,
                        raw_squeeze_bytes: LANE_RATE_BYTES,
                        preceding_absorb_calls: 1,
                        preceding_absorb_bytes: 8,
                        ..SqueezePhase::default()
                    },
                ],
                absorb_calls: 4,
                absorb_bytes: 33 + LANE_RATE_BYTES,
                absorb_blocks: 5,
                squeeze_calls: 4,
                squeeze_bytes: 56 + LANE_RATE_BYTES,
                field_draw_calls: 2,
                field_draws: 3,
                raw_squeeze_calls: 2,
                raw_squeeze_bytes: 8 + LANE_RATE_BYTES,
                max_phase_bytes: LANE_RATE_BYTES,
                max_phase_blocks: 1,
                squeeze_blocks: 2,
            }
        );
    }

    // keep: (d) the batching draw immediately follows all 256 growth coefficients
    #[test]
    fn literal_field_vectors_exceed_ten_squeeze_blocks() {
        let inventory = DuplexEventInventory::from_events(&[
            TranscriptEvent::Challenges(vec![F128::zero(); 256]),
            TranscriptEvent::Challenges(vec![F128::zero()]),
        ])
        .unwrap();
        assert_eq!((inventory.phases.len(), inventory.field_draws), (1, 257));
        assert_eq!(
            (inventory.max_phase_bytes, inventory.max_phase_blocks),
            (4112, 33)
        );
    }

    // keep: (a) empty logs have no phase and an initial squeeze needs no absorb
    #[test]
    fn no_draw_has_no_phase_and_initial_draw_needs_no_absorb() {
        assert_eq!(
            DuplexEventInventory::from_events(&[
                TranscriptEvent::Absorb(vec![]),
                TranscriptEvent::Challenges(vec![]),
                TranscriptEvent::Squeeze(0),
            ]),
            Ok(DuplexEventInventory::default())
        );
        let inventory = DuplexEventInventory::from_events(&[
            TranscriptEvent::Squeeze(8),
            TranscriptEvent::Absorb(vec![0; 8]),
        ])
        .unwrap();
        assert_eq!(
            inventory.phases,
            vec![SqueezePhase {
                squeeze_calls: 1,
                squeeze_bytes: 8,
                raw_squeeze_calls: 1,
                raw_squeeze_bytes: 8,
                ..SqueezePhase::default()
            }]
        );
        assert_eq!(inventory.absorb_bytes, 8);
    }

    // keep: (e) rejects overflow in squeeze phase and total counters
    #[test]
    fn counters_reject_overflow_with_no_large_allocation() {
        for events in [
            vec![
                TranscriptEvent::Squeeze(usize::MAX),
                TranscriptEvent::Squeeze(1),
            ],
            vec![
                TranscriptEvent::Squeeze(usize::MAX),
                TranscriptEvent::Absorb(vec![0]),
                TranscriptEvent::Squeeze(1),
            ],
        ] {
            assert_eq!(
                DuplexEventInventory::from_events(&events),
                Err(WireBoundError::CounterOverflow)
            );
        }
    }
}
