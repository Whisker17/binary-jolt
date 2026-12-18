//! Batch proofs of kernels, checked against their dense relations.

use super::relation::Relation;
use super::{ONE, ZERO};
use binary_jolt_transcript::sumcheck::{
    append_scheduled_round, BinaryDegreeSchedule, BINARY_ROUND_ENCODING,
};
use jolt_field::{CanonicalBytes, F128};
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_sumcheck::{
    grind_round, prove_batch_with_groups, BatchMember, BatchPrelude, BooleanHypercube,
    ClearSumcheckRecorder, CompressedSumcheckProof, DegreeSchedule, EvaluationClaim, FinishWork,
    GroupedRounds, ProveRounds, ProvedBatch, RoundGroup, RoundGroupMember, RoundLabels,
    RoundMember, RoundScheduler, RoundWork, SequentialRounds, SumcheckError, SumcheckRecorder,
    SumcheckVerifier,
};
use jolt_transcript::{
    protocol_tag, prover_transcript, FieldTranscript, Keccak, ProverState, Transcript,
};
use std::sync::OnceLock;

/// Runs members and finishes in reverse declaration order.
pub struct ReverseRounds;

impl RoundScheduler<F128> for ReverseRounds {
    fn batch_prove_round(
        &mut self,
        work: &mut [RoundWork<'_, F128>],
    ) -> Result<(), SumcheckError<F128>> {
        work.iter_mut().rev().try_for_each(RoundWork::run)
    }

    fn batch_finish_rounds(
        &mut self,
        finishes: &mut [FinishWork<'_, F128>],
    ) -> Result<(), SumcheckError<F128>> {
        finishes.iter_mut().rev().try_for_each(FinishWork::run)
    }
}

/// Keeps the messages a member sends itself; a grouped member sends none.
struct Recorded<'a> {
    core: &'a mut dyn ProveRounds<F128>,
    messages: Vec<UnivariatePoly<F128>>,
}

impl ProveRounds<F128> for Recorded<'_> {
    fn num_rounds(&self) -> usize {
        self.core.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let message = self.core.prove_round(bind, round, previous_claim)?;
        self.messages.push(message.clone());
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.finish_rounds(bind)
    }

    fn round_group(&self) -> Option<RoundGroupMember> {
        self.core.round_group()
    }

    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.core.accept_group_round(bind, round)
    }

    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.accept_group_finish(bind)
    }
}

/// One proof of a batch, with what its wire bytes do not show.
pub struct Recording {
    /// The unweighted messages of each member.
    messages: Vec<Vec<UnivariatePoly<F128>>>,
    proved: ProvedBatch<F128>,
    proof: CompressedSumcheckProof<F128>,
    /// The verifier message that follows the terminal values.
    next: [u8; 32],
}

/// One batch over relations with equal round counts, and its batching coefficients.
pub struct Batch<'a> {
    members: Vec<(&'a Relation, F128)>,
    prelude: BatchPrelude<F128>,
    reference: OnceLock<Recording>,
}

impl<'a> Batch<'a> {
    pub fn new(members: Vec<(&'a Relation, F128)>) -> Self {
        let claims = members.iter().map(|(relation, _)| relation.claim());
        let claims = claims.collect();
        Self::claiming(members, claims)
    }

    /// One relation at the coefficient squeezed after its claim.
    pub fn derived(relation: &'a Relation) -> Self {
        Self::deriving(relation, relation.claim())
    }

    fn deriving(relation: &'a Relation, claim: F128) -> Self {
        let (_, coefficient) = opening(&[claim]);
        Self::claiming(vec![(relation, coefficient)], vec![claim])
    }

    /// A batch declaring `claims`, which need not be the relations' sums.
    fn claiming(members: Vec<(&'a Relation, F128)>, claims: Vec<F128>) -> Self {
        let rounds = members[0].0.rounds();
        let degree = members.iter().map(|(relation, _)| relation.degree()).max();
        let prelude = BatchPrelude::try_new_scheduled(
            members
                .iter()
                .zip(claims)
                .map(|(&(_, coefficient), input_claim)| BatchMember {
                    input_claim,
                    coefficient,
                    windows: vec![(0, rounds)],
                })
                .collect(),
            DegreeSchedule::binary_uniform(rounds, degree.unwrap()),
        )
        .unwrap();
        Self {
            members,
            prelude,
            reference: OnceLock::new(),
        }
    }

    /// `core` proves a claim off by `error`: every round verifies, and the
    /// terminal relation refuses the proof.
    pub fn check_false_claim(
        relation: &'a Relation,
        error: F128,
        core: &mut dyn ProveRounds<F128>,
    ) -> ProvedBatch<F128> {
        let batch = Self::claiming(vec![(relation, ONE)], vec![relation.claim() + error]);
        let recording = batch
            .prove(&mut [core], &mut [], &mut SequentialRounds)
            .unwrap();
        let (reduced, _) = batch.verify(&recording.proof).unwrap();
        assert_eq!(reduced.point.as_slice(), recording.proved.challenges);
        assert_ne!(reduced.value, batch.value(reduced.point.as_slice()));
        recording.proved
    }

    /// `core` is given a claim off by `error`: its proof fails a round check, or
    /// the verifier or the terminal relation refuses it.
    pub fn check_claim_rejected(
        relation: &'a Relation,
        error: F128,
        core: &mut dyn ProveRounds<F128>,
    ) {
        let batch = Self::deriving(relation, relation.claim() + error);
        match batch.prove(&mut [core], &mut [], &mut SequentialRounds) {
            Ok(recording) => {
                let accepted = batch.verify(&recording.proof).is_ok_and(|(reduced, _)| {
                    reduced.value == batch.value(reduced.point.as_slice())
                });
                assert!(!accepted, "the false claim was accepted");
            }
            Err(SumcheckError::RoundCheckFailed { .. }) => {}
            Err(error) => panic!("unrelated failure: {error:?}"),
        }
    }

    /// Proves `cores` with [`SequentialRounds`] and checks the proof as [`Self::check_with`] does.
    pub fn check(&self, cores: &mut [&mut dyn ProveRounds<F128>]) -> ProvedBatch<F128> {
        self.check_with(cores, &mut [], &mut SequentialRounds)
    }

    /// Every member's messages, the proof and the transcript after it equal the
    /// [`Self::reference`], and the proof passes [`Self::check_proof`].
    pub fn check_with(
        &self,
        cores: &mut [&mut dyn ProveRounds<F128>],
        groups: &mut [&mut dyn GroupedRounds<F128>],
        scheduler: &mut dyn RoundScheduler<F128>,
    ) -> ProvedBatch<F128> {
        let recording = self.prove(cores, groups, scheduler).unwrap();
        let reference = self.reference.get_or_init(|| self.reference());
        let members = recording.messages.iter().zip(&reference.messages);
        for (member, (messages, expected)) in members.enumerate() {
            if cores[member].round_group().is_some() {
                assert!(messages.is_empty(), "member {member}");
            } else {
                assert_eq!(messages, expected, "member {member}");
            }
        }
        assert_eq!(recording.proved, reference.proved);
        assert_eq!(recording.proof, reference.proof);
        assert_eq!(
            coefficient_bytes(&recording.proof),
            coefficient_bytes(&reference.proof)
        );
        assert_eq!(recording.next, reference.next);
        self.check_proof(&recording);
        recording.proved
    }

    /// Terminal claims equal the relations' values, the proof verifies to the
    /// prover's transcript, and a changed coefficient in the last round fails the
    /// terminal relation.
    pub fn check_proof(&self, recording: &Recording) {
        let proved = &recording.proved;
        assert_eq!(proved.member_claims, self.values(&proved.challenges));
        let (reduced, next) = self.verify(&recording.proof).unwrap();
        assert_eq!(reduced.point.as_slice(), proved.challenges);
        assert_eq!(reduced.value, self.value(reduced.point.as_slice()));
        assert_eq!(next, recording.next);

        let mut proof = recording.proof.clone();
        let last = proof.round_polynomials.last_mut().unwrap();
        let mut coefficients = last.coeffs_except_linear_term().to_vec();
        coefficients[0] += ONE;
        *last = CompressedPoly::new(coefficients);
        self.regrind(&mut proof);
        let (reduced, _) = self.verify(&proof).unwrap();
        assert_ne!(reduced.value, self.value(reduced.point.as_slice()));
    }

    /// The recording the definitions give, made without the batch prover: each
    /// round absorbs the weighted sum of the members' dense messages.
    fn reference(&self) -> Recording {
        let degree = self.prelude.max_degree;
        let (mut transcript, _) = opening(&self.claims());
        let mut recorder = ClearSumcheckRecorder::new();
        let mut messages = vec![Vec::new(); self.members.len()];
        let mut challenges = Vec::new();
        let mut claim = self.prelude.claimed_sum;
        for _ in 0..self.members[0].0.rounds() {
            let mut sum = vec![ZERO; degree + 1];
            for (&(relation, coefficient), messages) in self.members.iter().zip(&mut messages) {
                let message = relation.message(&challenges);
                for (total, &term) in sum.iter_mut().zip(message.coefficients()) {
                    *total += coefficient * term;
                }
                messages.push(message);
            }
            let sum = UnivariatePoly::new(sum);
            assert_eq!(sum.evaluate(ZERO) + sum.evaluate(ONE), claim);
            let challenge = recorder
                .absorb_round_with_encoding(&sum, degree, BINARY_ROUND_ENCODING, &mut transcript)
                .unwrap();
            claim = sum.evaluate(challenge);
            challenges.push(challenge);
        }
        assert_eq!(claim, self.value(&challenges));
        let member_claims = self.values(&challenges);
        let recorded = recorder.finish(&member_claims, &mut transcript).unwrap();
        Recording {
            messages,
            proved: ProvedBatch {
                challenges,
                final_claim: claim,
                member_claims,
            },
            proof: recorded.proof,
            next: transcript.verifier_message(),
        }
    }

    pub fn prove(
        &self,
        cores: &mut [&mut dyn ProveRounds<F128>],
        groups: &mut [&mut dyn GroupedRounds<F128>],
        scheduler: &mut dyn RoundScheduler<F128>,
    ) -> Result<Recording, SumcheckError<F128>> {
        let mut cores: Vec<_> = cores
            .iter_mut()
            .map(|core| Recorded {
                core: &mut **core,
                messages: Vec::new(),
            })
            .collect();
        let mut members: Vec<_> = cores
            .iter_mut()
            .map(|core| RoundMember {
                rounds: core,
                labels: RoundLabels::NONE,
            })
            .collect();
        let mut groups: Vec<_> = groups
            .iter_mut()
            .map(|group| RoundGroup {
                rounds: &mut **group,
                labels: RoundLabels::NONE,
            })
            .collect();
        let mut recorder = ClearSumcheckRecorder::new();
        let mut transcript = transcript();
        recorder.absorb_input_claims(&self.claims(), &mut transcript);
        let _: F128 = transcript.challenge()?;
        let proved = prove_batch_with_groups(
            &self.prelude,
            &mut members,
            &mut groups,
            scheduler,
            &mut recorder,
            &mut transcript,
        )?;
        let recorded = recorder.finish(&proved.member_claims, &mut transcript)?;
        Ok(Recording {
            messages: cores.into_iter().map(|core| core.messages).collect(),
            proved,
            proof: recorded.proof,
            next: transcript.verifier_message(),
        })
    }

    /// The reduced claim, and the verifier message that follows the relations'
    /// own values at its point.
    fn verify(
        &self,
        proof: &CompressedSumcheckProof<F128>,
    ) -> Result<(EvaluationClaim<F128>, [u8; 32]), SumcheckError<F128>> {
        let (mut transcript, _) = opening(&self.claims());
        let reduced = SumcheckVerifier::verify_compressed_scheduled(
            self.prelude.claimed_sum,
            self.prelude.degree_schedule(),
            proof,
            BooleanHypercube,
            &mut transcript,
        )?;
        transcript.append_values(&self.values(reduced.point.as_slice()));
        Ok((reduced, transcript.verifier_message()))
    }

    /// Recomputes the nonces, so a changed message reaches the terminal relation.
    fn regrind(&self, proof: &mut CompressedSumcheckProof<F128>) {
        let (mut transcript, _) = opening(&self.claims());
        proof.pow_nonces.clear();
        for (round, polynomial) in proof.round_polynomials.iter().enumerate() {
            append_scheduled_round(&mut transcript, polynomial.coeffs_except_linear_term());
            grind_round::<F128, _>(
                self.prelude.max_degree,
                round,
                &mut proof.pow_nonces,
                &mut transcript,
            )
            .unwrap();
            let _: F128 = transcript.challenge().unwrap();
        }
    }

    fn claims(&self) -> Vec<F128> {
        let members = self.prelude.members.iter();
        members.map(|member| member.input_claim).collect()
    }

    fn values(&self, point: &[F128]) -> Vec<F128> {
        let members = self.members.iter();
        members.map(|(relation, _)| relation.value(point)).collect()
    }

    fn value(&self, point: &[F128]) -> F128 {
        self.members
            .iter()
            .map(|&(relation, coefficient)| coefficient * relation.value(point))
            .sum()
    }
}

fn transcript() -> ProverState<Keccak> {
    prover_transcript::<Keccak>(&protocol_tag(b"binary-jolt-kernels-tests"), b"")
}

/// The transcript once the verifier knows the input claims, and the coefficient
/// squeezed from it, which only [`Batch::derived`] uses.
fn opening(claims: &[F128]) -> (ProverState<Keccak>, F128) {
    let mut transcript = transcript();
    for claim in claims {
        transcript.append(claim);
    }
    let coefficient = transcript.challenge().unwrap();
    (transcript, coefficient)
}

fn coefficient_bytes(proof: &CompressedSumcheckProof<F128>) -> Vec<Vec<u8>> {
    let rounds = proof.round_polynomials.iter();
    rounds
        .map(|round| {
            let coefficients = round.coeffs_except_linear_term().iter();
            coefficients
                .flat_map(CanonicalBytes::to_bytes_le_vec)
                .collect()
        })
        .collect()
}

/// The coefficients without trailing zeros.
pub fn trimmed(coefficients: &[F128]) -> Vec<F128> {
    let length = coefficients
        .iter()
        .rposition(|&coefficient| coefficient != ZERO)
        .map_or(0, |last| last + 1);
    coefficients[..length].to_vec()
}
