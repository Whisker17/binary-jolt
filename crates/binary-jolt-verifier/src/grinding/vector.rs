//! Explicit phase-site nonce ownership, independent of round and PCS search.
use super::{GrindBits, GroupKind, PhaseSite};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
#[cfg(any(test, feature = "prover"))]
use jolt_transcript::ProverTranscript;
use std::borrow::Cow;
use thiserror::Error;

mod stream;
pub use stream::{Reading, StreamPhases};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum GrindingError {
    #[error("proof-of-work search exhausted at site {site}")]
    Exhausted { site: usize },
    #[error("proof-of-work nonce out of range at site {site}")]
    NonceOutOfRange { site: usize },
    #[error("proof-of-work predicate failed at site {site}")]
    PredicateFailed { site: usize },
    #[error("missing proof-of-work nonce at site {site}")]
    MissingNonce { site: usize },
    #[error("unused proof-of-work nonces")]
    LeftoverNonces,
    #[error("unexpected challenge draw at proof-of-work site {site}")]
    PlanMismatch { site: usize },
    #[error("proof-of-work plan not exhausted")]
    PlanNotExhausted,
}

/// Nonces of positive phases, in table order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhaseNonces(pub Vec<u64>);

/// A cursor entry derived from a priced phase table.
#[derive(Clone)]
pub struct PlannedPhase {
    pub(super) site: PhaseSite,
    pub(super) groups: Vec<GroupKind>,
    pub(super) bits: Option<GrindBits>,
}

impl PlannedPhase {
    pub fn site(&self) -> PhaseSite {
        self.site
    }

    pub fn groups(&self) -> &[GroupKind] {
        &self.groups
    }
}

/// Explicit capability for the protected field phases outside sumcheck and PCS.
pub trait VectorChallenges<T: FieldTranscript<F128>> {
    /// Checks the single draw's width against the scheduled point.
    fn draw(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        len: usize,
    ) -> Result<Vec<F128>, GrindingError>;

    /// Grinds before the draws and completes the phase only after every group is drawn.
    fn phase<R, E: From<GrindingError>>(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        draw: impl FnOnce(&mut PhaseDraws<'_, T>) -> Result<R, E>,
    ) -> Result<R, E>;

    /// Replaces the planned sites before the first site is met, for a
    /// statement whose present families add protected draws to the native plan.
    fn replan(&mut self, phases: Vec<PlannedPhase>) -> Result<(), GrindingError>;
}
#[derive(Default)]
#[cfg_attr(feature = "test-utils", derive(Clone))]
struct PhaseCursor {
    plan: Vec<PlannedPhase>,
    next: usize,
    nonce: usize,
    failed: bool,
}

impl PhaseCursor {
    fn planned(plan: Vec<PlannedPhase>) -> Self {
        Self {
            plan,
            ..Self::default()
        }
    }

    fn enter(&mut self, site: PhaseSite) -> Result<Option<GrindBits>, GrindingError> {
        let at = self.next;
        let mismatch = GrindingError::PlanMismatch { site: at };
        if self.failed {
            return Err(mismatch);
        }
        self.failed = true;
        let entry = self.plan.get(at).ok_or(mismatch)?;
        if entry.site != site {
            return Err(mismatch);
        }
        Ok(entry.bits)
    }

    fn complete(&mut self) {
        self.failed = false;
        self.next += 1;
    }

    fn draw<T: FieldTranscript<F128>, R, E: From<GrindingError>>(
        &mut self,
        transcript: &mut T,
        draw: impl FnOnce(&mut PhaseDraws<'_, T>) -> Result<R, E>,
    ) -> Result<R, E> {
        let at = self.next;
        let mismatch = GrindingError::PlanMismatch { site: at };
        let entry = self.plan.get(at).ok_or(mismatch)?;
        let mut draws = PhaseDraws {
            transcript,
            groups: &entry.groups,
            at,
        };
        let result = draw(&mut draws)?;
        if !draws.groups.is_empty() {
            return Err(mismatch.into());
        }
        self.complete();
        Ok(result)
    }

    fn replan(&mut self, phases: Vec<PlannedPhase>) -> Result<(), GrindingError> {
        if self.failed || self.next != 0 {
            self.failed = true;
            return Err(GrindingError::PlanMismatch { site: self.next });
        }
        self.plan = phases;
        Ok(())
    }

    fn finish(&self) -> Result<(), GrindingError> {
        if self.failed || self.next != self.plan.len() {
            Err(GrindingError::PlanNotExhausted)
        } else {
            Ok(())
        }
    }
}

/// The field draws of the active phase, checked against the planned groups before squeezing.
pub struct PhaseDraws<'a, T> {
    transcript: &'a mut T,
    groups: &'a [GroupKind],
    at: usize,
}

impl<T: FieldTranscript<F128>> PhaseDraws<'_, T> {
    fn consume(&mut self, group: GroupKind) -> Result<(), GrindingError> {
        if group.is_empty() {
            return Ok(());
        }
        let Some((expected, rest)) = self.groups.split_first() else {
            return Err(GrindingError::PlanMismatch { site: self.at });
        };
        if *expected != group {
            return Err(GrindingError::PlanMismatch { site: self.at });
        }
        self.groups = rest;
        Ok(())
    }

    #[track_caller]
    pub fn vector(&mut self, group: GroupKind) -> Result<Vec<F128>, GrindingError> {
        match group {
            GroupKind::Point { len } => self.point(len),
            GroupKind::DoublePoint { len } => {
                self.consume(group)?;
                self.squeeze(len)
            }
            GroupKind::Linear { len } => self.linear(len),
            GroupKind::Powers { .. } | GroupKind::ColumnPoint { .. } => {
                Err(GrindingError::PlanMismatch { site: self.at })
            }
        }
    }

    #[track_caller]
    pub fn point(&mut self, len: usize) -> Result<Vec<F128>, GrindingError> {
        self.consume(GroupKind::Point { len })?;
        self.squeeze(len)
    }

    /// All independent zero-check points share one protected squeeze.
    pub(crate) fn outer_points(
        &mut self,
        trace: usize,
        product: &[usize],
    ) -> Result<(Vec<F128>, Vec<Vec<F128>>), GrindingError> {
        let tau = self.point(trace)?;
        let product = product
            .iter()
            .map(|&m| self.point(m))
            .collect::<Result<_, _>>()?;
        Ok((tau, product))
    }

    #[track_caller]
    pub fn point_scalars(&mut self, len: usize) -> Result<Vec<F128>, GrindingError> {
        self.consume(GroupKind::Point { len })?;
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            values.push(self.squeeze_scalar()?);
        }
        Ok(values)
    }

    #[track_caller]
    pub fn linear(&mut self, len: usize) -> Result<Vec<F128>, GrindingError> {
        self.consume(GroupKind::Linear { len })?;
        self.squeeze(len)
    }

    /// Draws one linear group across separate transcript vector calls.
    #[track_caller]
    pub fn linear_parts(
        &mut self,
        lengths: impl IntoIterator<Item = usize> + Clone,
    ) -> Result<Vec<Vec<F128>>, GrindingError> {
        self.consume(GroupKind::Linear {
            len: lengths.clone().into_iter().sum(),
        })?;
        let mut values = Vec::new();
        for len in lengths {
            values.push(self.squeeze(len)?);
        }
        Ok(values)
    }

    /// Draws successive linear groups in one transcript vector call.
    #[track_caller]
    pub fn linear_block(&mut self, lengths: &[usize]) -> Result<Vec<F128>, GrindingError> {
        for &len in lengths {
            self.consume(GroupKind::Linear { len })?;
        }
        self.squeeze(lengths.iter().sum())
    }

    /// The slot reader draws the lane pair and the two multipliers immediately
    /// after the last gather. Account for them here without drawing them twice.
    #[track_caller]
    pub(crate) fn gather_lambdas<const N: usize>(&mut self) -> Result<[F128; N], GrindingError> {
        if self.groups.len() == 2 {
            self.consume(GroupKind::Linear { len: N + 2 })?;
            self.consume(GroupKind::Linear { len: 2 })?;
        } else {
            self.consume(GroupKind::Linear { len: N })?;
        }
        let mut coefficients = [F128::default(); N];
        for coefficient in &mut coefficients {
            *coefficient = self.squeeze_scalar()?;
        }
        Ok(coefficients)
    }

    #[track_caller]
    pub fn linear_scalars(&mut self, len: usize) -> Result<Vec<F128>, GrindingError> {
        self.consume(GroupKind::Linear { len })?;
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            values.push(self.squeeze_scalar()?);
        }
        Ok(values)
    }

    #[track_caller]
    pub fn scalar(&mut self) -> Result<F128, GrindingError> {
        self.consume(GroupKind::Linear { len: 1 })?;
        self.squeeze_scalar()
    }

    #[track_caller]
    fn squeeze(&mut self, len: usize) -> Result<Vec<F128>, GrindingError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        self.transcript
            .challenge_vector(len)
            .map_err(|_| GrindingError::PredicateFailed { site: self.at })
    }

    #[track_caller]
    fn squeeze_scalar(&mut self) -> Result<F128, GrindingError> {
        self.transcript
            .challenge()
            .map_err(|_| GrindingError::PredicateFailed { site: self.at })
    }
}

#[cfg(any(test, feature = "prover"))]
#[derive(Default)]
#[cfg_attr(feature = "test-utils", derive(Clone))]
pub struct VectorProver {
    nonces: PhaseNonces,
    cursor: PhaseCursor,
}
#[cfg(any(test, feature = "prover"))]
impl VectorProver {
    pub fn for_statement(plan: Vec<PlannedPhase>) -> Self {
        Self {
            nonces: PhaseNonces::default(),
            cursor: PhaseCursor::planned(plan),
        }
    }
    pub fn completed_phases(&self) -> &[PlannedPhase] {
        self.cursor.plan.get(..self.cursor.next).unwrap_or(&[])
    }

    pub fn drawn_elements(&self) -> usize {
        self.completed_phases()
            .iter()
            .flat_map(|phase| phase.groups())
            .map(|group| group.len())
            .sum()
    }

    pub fn finish(self) -> Result<PhaseNonces, GrindingError> {
        self.cursor.finish()?;
        Ok(self.nonces)
    }

    /// Snapshots `(nonce_index, phase_index)` before a sub-stage for replay.
    pub fn checkpoint(&self) -> (usize, usize) {
        (self.nonces.0.len(), self.cursor.next)
    }

    /// Returns the nonces and planned phases consumed since `checkpoint`.
    pub fn replay_slice(
        &self,
        (nonce_start, phase_start): (usize, usize),
    ) -> (PhaseNonces, Vec<PlannedPhase>) {
        let nonces = self
            .nonces
            .0
            .get(nonce_start..)
            .unwrap_or_default()
            .to_vec();
        let plan = self
            .cursor
            .plan
            .get(phase_start..self.cursor.next)
            .unwrap_or_default()
            .to_vec();
        (PhaseNonces(nonces), plan)
    }
}
#[cfg(any(test, feature = "prover"))]
impl<T: FieldTranscript<F128> + ProverTranscript> VectorChallenges<T> for VectorProver {
    fn draw(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        len: usize,
    ) -> Result<Vec<F128>, GrindingError> {
        self.phase(transcript, site, |draws| draws.point(len))
    }

    fn phase<R, E: From<GrindingError>>(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        draw: impl FnOnce(&mut PhaseDraws<'_, T>) -> Result<R, E>,
    ) -> Result<R, E> {
        let nonce = self.grind(transcript, site)?;
        self.nonces.0.extend(nonce);
        self.cursor.draw(transcript, draw)
    }

    fn replan(&mut self, phases: Vec<PlannedPhase>) -> Result<(), GrindingError> {
        self.cursor.replan(phases)
    }
}
#[cfg(any(test, feature = "prover"))]
impl VectorProver {
    /// Emits the nonce of each positive physical phase before drawing its groups.
    pub fn writing<'a, T: FieldTranscript<F128> + ProverTranscript>(
        &'a mut self,
        emit: impl FnMut(u64) + 'a,
    ) -> impl VectorChallenges<T> + 'a {
        Writing(self, emit)
    }

    fn grind<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
    ) -> Result<Option<u64>, GrindingError> {
        let bits = self.cursor.enter(site)?;
        let nonce = transcript
            .public_grind(bits.map_or(0, |b| b.get().into()))
            .map_err(|_| GrindingError::Exhausted {
                site: self.cursor.next,
            })?;
        Ok(nonce)
    }
}

#[cfg(any(test, feature = "prover"))]
struct Writing<'a, F>(&'a mut VectorProver, F);

#[cfg(any(test, feature = "prover"))]
impl<T: FieldTranscript<F128> + ProverTranscript, F: FnMut(u64)> VectorChallenges<T>
    for Writing<'_, F>
{
    fn draw(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        len: usize,
    ) -> Result<Vec<F128>, GrindingError> {
        self.phase(transcript, site, |draws| draws.point(len))
    }

    fn phase<R, E: From<GrindingError>>(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        draw: impl FnOnce(&mut PhaseDraws<'_, T>) -> Result<R, E>,
    ) -> Result<R, E> {
        if let Some(nonce) = self.0.grind(transcript, site)? {
            (self.1)(nonce);
        }
        self.0.cursor.draw(transcript, draw)
    }

    fn replan(&mut self, phases: Vec<PlannedPhase>) -> Result<(), GrindingError> {
        self.0.cursor.replan(phases)
    }
}

pub struct VectorVerifier<'a> {
    nonces: Cow<'a, [u64]>,
    cursor: PhaseCursor,
}
impl VectorVerifier<'static> {
    pub fn new(nonces: PhaseNonces) -> Self {
        Self {
            nonces: Cow::Owned(nonces.0),
            cursor: PhaseCursor::default(),
        }
    }
    pub fn planned(nonces: PhaseNonces, plan: Vec<PlannedPhase>) -> Self {
        Self {
            nonces: Cow::Owned(nonces.0),
            cursor: PhaseCursor::planned(plan),
        }
    }
}
impl VectorVerifier<'_> {
    pub fn finish(self) -> Result<(), GrindingError> {
        self.cursor.finish()?;
        if self.cursor.nonce != self.nonces.len() {
            return Err(GrindingError::LeftoverNonces);
        }
        Ok(())
    }
}
impl<T: FieldTranscript<F128>> VectorChallenges<T> for VectorVerifier<'_> {
    fn draw(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        len: usize,
    ) -> Result<Vec<F128>, GrindingError> {
        self.phase(transcript, site, |draws| draws.point(len))
    }

    fn phase<R, E: From<GrindingError>>(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
        draw: impl FnOnce(&mut PhaseDraws<'_, T>) -> Result<R, E>,
    ) -> Result<R, E> {
        self.grind(transcript, site)?;
        self.cursor.draw(transcript, draw)
    }

    fn replan(&mut self, phases: Vec<PlannedPhase>) -> Result<(), GrindingError> {
        self.cursor.replan(phases)
    }
}
impl VectorVerifier<'_> {
    fn grind<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        site: PhaseSite,
    ) -> Result<(), GrindingError> {
        let bits = self.cursor.enter(site)?;
        let nonce =
            if let Some(bits) = bits {
                let n = self.nonces.get(self.cursor.nonce).copied().ok_or(
                    GrindingError::MissingNonce {
                        site: self.cursor.next,
                    },
                )?;
                if n >= bits.nonce_bound() {
                    return Err(GrindingError::NonceOutOfRange {
                        site: self.cursor.next,
                    });
                }
                self.cursor.nonce += 1;
                Some(n)
            } else {
                None
            };
        transcript
            .check_public_grind(bits.map_or(0, |b| b.get().into()), nonce)
            .map_err(|_| GrindingError::PredicateFailed {
                site: self.cursor.next,
            })?;
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "native vector admission and state fixtures"
)]
mod tests {
    use super::*;
    use crate::grinding::{PhaseGroups, PhaseTable};
    use crate::transcript::BinaryJoltTranscript;
    use binary_jolt_transcript::LaneKeccak;
    fn native() -> BinaryJoltTranscript {
        jolt_transcript::prover_transcript::<LaneKeccak>(&[3; 32], &7u64)
    }
    fn plan(points: &[(PhaseSite, usize)]) -> Vec<PlannedPhase> {
        PhaseTable::for_phases(points.iter().map(|&(site, len)| {
            let mut phase = PhaseGroups::new(site);
            phase.push(GroupKind::Point { len }, 0);
            phase
        }))
        .unwrap()
        .planned_phases()
    }

    // keep: (b) drawing only the RAM point leaves the Output squeeze run unfinished
    #[test]
    fn output_cursor_requires_register_coefficients() {
        let plan = PhaseTable::new(6, 4, 5, None).unwrap().planned_phases();
        let mut cursor = VectorProver::for_statement(plan);
        let mut transcript = native();
        let _ = cursor.draw(&mut transcript, PhaseSite::F2, 12).unwrap();
        let _ = cursor.draw(&mut transcript, PhaseSite::Output, 5).unwrap();
        assert_eq!(cursor.finish(), Err(GrindingError::PlanNotExhausted));
    }

    // keep: (e) vector verifier rejects missing nonces before drawing
    #[test]
    fn explicit_vectors_check_order_nonces_and_first_failure() {
        let mut prover = native();
        let native_plan = plan(&[(PhaseSite::F2, 3), (PhaseSite::Output, 1)]);
        let mut state = VectorProver::for_statement(native_plan.clone());
        let mut expected = Vec::new();
        for (site, len) in [(PhaseSite::F2, 3), (PhaseSite::Output, 1)] {
            expected.push(state.draw(&mut prover, site, len).unwrap());
        }
        let nonces = state.finish().unwrap();
        assert_eq!(nonces.0.len(), 1);
        let mut verifier = native();
        let mut state = VectorVerifier::planned(nonces, native_plan.clone());
        for ((site, len), values) in [(PhaseSite::F2, 3), (PhaseSite::Output, 1)]
            .into_iter()
            .zip(expected)
        {
            assert_eq!(state.draw(&mut verifier, site, len).unwrap(), values);
        }
        state.finish().unwrap();
        assert_eq!(
            binary_jolt_transcript::inspect_prover_lane(&prover),
            binary_jolt_transcript::inspect_prover_lane(&verifier)
        );
        let mut bad = VectorVerifier::planned(PhaseNonces::default(), native_plan.clone());
        let before = binary_jolt_transcript::inspect_prover_lane(&verifier);
        assert_eq!(
            bad.draw(&mut verifier, PhaseSite::F2, 3),
            Err(GrindingError::MissingNonce { site: 0 })
        );
        assert!(bad.draw(&mut verifier, PhaseSite::F2, 3).is_err());
        assert_eq!(
            binary_jolt_transcript::inspect_prover_lane(&verifier),
            before
        );
        let mut wrong = VectorProver::for_statement(native_plan.clone());
        assert!(wrong.draw(&mut verifier, PhaseSite::Output, 1).is_err());
        assert!(wrong.finish().is_err());

        let mut wrong_width = VectorProver::for_statement(vec![PlannedPhase {
            site: PhaseSite::F2,
            groups: vec![GroupKind::Point { len: 3 }],
            bits: GrindBits::new(2),
        }]);
        assert_eq!(
            wrong_width.draw(&mut verifier, PhaseSite::F2, 2),
            Err(GrindingError::PlanMismatch { site: 0 })
        );
        assert!(wrong_width.finish().is_err());
    }

    // keep: (d) positive phases consume one inline word and free phases consume none
    #[test]
    fn phase_stream_checks_sites_in_draw_order() {
        use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
        use crate::proof::stream::Stream;
        let plan = plan(&POINTS);
        let mut prover = native();
        let mut state = VectorProver::for_statement(plan.clone());
        let mut bytes = Vec::new();
        walk(
            &mut state.writing(|word| bytes.extend(word.to_le_bytes())),
            &mut prover,
        )
        .unwrap();
        assert_eq!(state.finish().unwrap(), PhaseNonces::default());
        assert_eq!(bytes.len(), 16);
        let verify = |bytes: &[u8]| {
            let mut transcript = native();
            let mut phases = StreamPhases::new(plan.clone());
            let mut stream = Stream::new(bytes, 72);
            phases.with(&mut stream, &mut transcript, |transcript, reader| {
                walk(reader, transcript)?;
                Ok(())
            })?;
            phases.finish()?;
            stream.finish()?;
            Ok::<_, BinaryJoltVerifierError>(binary_jolt_transcript::inspect_prover_lane(
                &transcript,
            ))
        };
        assert_eq!(
            verify(&bytes).unwrap(),
            binary_jolt_transcript::inspect_prover_lane(&prover)
        );
        assert!(matches!(
            verify(bytes.split_at(8).0),
            Err(BinaryJoltVerifierError::Wire {
                at: 80,
                error: ProofDecodeError::Truncated,
            })
        ));
        *bytes.last_mut().unwrap() |= 0x80;
        assert!(matches!(
            verify(&bytes),
            Err(BinaryJoltVerifierError::Wire {
                at: 80,
                error: ProofDecodeError::ProofShape,
            })
        ));
    }

    const POINTS: [(PhaseSite, usize); 4] = [
        (PhaseSite::F2, 3),
        (PhaseSite::Link, 63),
        (PhaseSite::Output, 1),
        (PhaseSite::KeccakRecords, 1),
    ];

    fn walk<V: VectorChallenges<BinaryJoltTranscript>>(
        state: &mut V,
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<(), GrindingError> {
        for (site, len) in POINTS {
            drop(state.draw(transcript, site, len)?);
        }
        Ok(())
    }

    // keep: (e) a standalone phase rejects a different coordinate count before the draw.
    #[test]
    fn standalone_phase_rejects_wrong_draw_width() {
        let mut phase = PhaseGroups::new(PhaseSite::RamProtect);
        phase.push(GroupKind::Point { len: 4 }, 0);
        phase.push(GroupKind::Linear { len: 2 }, 0);
        phase.push(GroupKind::Linear { len: 1 }, 0);
        let plan = PhaseTable::for_phases([phase]).unwrap().planned_phases();
        let mut prover = VectorProver::for_statement(plan.clone());
        prover
            .phase(&mut native(), PhaseSite::RamProtect, |draws| {
                drop(draws.point(4)?);
                drop(draws.linear(2)?);
                drop(draws.linear(1)?);
                Ok::<(), GrindingError>(())
            })
            .unwrap();
        let nonces = prover.finish().unwrap();
        for (point, first, second) in [(3, 2, 1), (4, 1, 2)] {
            let mut verifier = VectorVerifier::planned(nonces.clone(), plan.clone());
            let rejection = verifier.phase(&mut native(), PhaseSite::RamProtect, |draws| {
                drop(draws.point(point)?);
                drop(draws.linear(first)?);
                drop(draws.linear(second)?);
                Ok::<(), GrindingError>(())
            });
            assert_eq!(rejection, Err(GrindingError::PlanMismatch { site: 0 }));
            assert_eq!(verifier.finish(), Err(GrindingError::PlanNotExhausted));
        }
    }

    /// A plan with present families meets its protected family phases in plan
    /// order, and each one's nonce is checked like a native site's.
    // keep: (e) planned family phases reject wrong order and invalid nonces
    #[test]
    fn planned_vectors_protect_family_phases_in_plan_order() {
        let sites = plan(&POINTS);
        let mut prover = native();
        let mut state = VectorProver::for_statement(sites.clone());
        walk(&mut state, &mut prover).unwrap();
        let nonces = state.finish().unwrap();
        assert_eq!(nonces.0.len(), 2);

        let verify = |nonces: PhaseNonces, sites: Vec<PlannedPhase>| {
            let mut verifier = native();
            let mut state = VectorVerifier::planned(nonces, sites);
            walk(&mut state, &mut verifier)?;
            state.finish()?;
            Ok::<_, GrindingError>(binary_jolt_transcript::inspect_prover_lane(&verifier))
        };
        assert_eq!(
            verify(nonces.clone(), sites.clone()).unwrap(),
            binary_jolt_transcript::inspect_prover_lane(&prover)
        );
        // The native order has no family site.
        assert_eq!(
            verify(
                nonces.clone(),
                plan(&[(PhaseSite::F2, 3), (PhaseSite::Output, 1)])
            ),
            Err(GrindingError::PlanMismatch { site: 1 })
        );
        let mut missing = nonces.clone();
        assert!(missing.0.pop().is_some());
        assert_eq!(
            verify(missing, sites.clone()),
            Err(GrindingError::MissingNonce { site: 1 })
        );
        let mut range = nonces;
        let link = sites
            .iter()
            .find(|phase| phase.site() == PhaseSite::Link)
            .unwrap();
        *range.0.last_mut().unwrap() = link.bits.unwrap().nonce_bound();
        assert_eq!(
            verify(range, sites),
            Err(GrindingError::NonceOutOfRange { site: 1 })
        );
    }
}
