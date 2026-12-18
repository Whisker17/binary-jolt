//! Prover side of family members hosted by a native batch, as specified in
//! `docs/book/src/05-layout.md`.
//!
//! The stage driver wraps its recorder in a [`HostedRecorder`]. With no hosted
//! member the wrapper forwards every call, so the native transcript is
//! unchanged. Otherwise it runs the idle native head rounds before the first
//! native round, adds each hosted member's weighted message to every native
//! message, and absorbs hosted claims after the native ones.
//!
//! Prefix-exit members ([`HostedProver::exits`]) instead take the batch's
//! first rounds under a [`PrefixExit`] schedule, as BitZ hosts its gathers in
//! `router.slots` (`docs/book/src/protocol/bitz.md`): their input claims
//! were absorbed when they were registered, and after their last round the
//! recorder sends the native running claim `c_native`.

use crate::recorder::StreamRecorder;
use binary_jolt_kernels::link::{PendingFolds, SharedFolds};
use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
use binary_jolt_verifier::stages::hosted::{boolean_rounds, HostSchedule, PrefixExit};
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    BatchPrelude, ProveRounds, RecordedSumcheck, RoundEncoding, RoundGroupKey, SumcheckError,
    SumcheckRecorder,
};
use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};
use jolt_verifier::VerifierError;
use rayon::prelude::*;
use std::collections::HashSet;

pub(crate) mod gf;
pub use gf::OuterProduct;

#[cfg(any(test, feature = "test-utils"))]
#[path = "../../tests/support/hosted.rs"]
mod standalone;
#[cfg(any(test, feature = "test-utils"))]
pub use standalone::prove_standalone;

pub mod device;
use device::{missing_completion, DeviceCompletion, HostedDeviceSpec};

/// A table whose fold at a challenge is cached for every member that binds it.
pub trait SharedFold: Sync {
    fn fold(&self, challenge: F128);
}

/// A hosted member's prover over its own tail window. Its descriptor and
/// output claims are what the verifier's `HostedMember` reads.
pub trait HostedProver: ProveRounds<F128> + Send + Sync {
    #[cfg(any(test, feature = "test-utils"))]
    fn cpu_kind(&self) -> Option<&'static str> {
        None
    }

    /// Borrows the round inputs before any binds are applied.
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        None
    }

    /// Product rows and their independent F2 point before the outer batch binds.
    fn outer_product(&self) -> Option<OuterProduct<'_>> {
        None
    }

    /// Installs continuation state after a device batch. Wire-only members
    /// can be published directly from their device-computed outputs.
    fn complete_from_device(
        &self,
        _point: &[F128],
        _wire: &[F128],
        completion: DeviceCompletion,
    ) -> Result<(), SumcheckError<F128>> {
        match completion {
            DeviceCompletion::Wire => Ok(()),
            DeviceCompletion::NativeCycles { .. } => Err(missing_completion("native cycle member")),
        }
    }

    /// The member's degree in each round of its own window, first round first.
    fn degrees(&self) -> &[usize];
    /// Members sharing this identity run serially in declaration order. This
    /// orders buffer retirement and prevents nested Rayon work from waiting on
    /// a sibling that holds the same shared-table lock.
    fn serial_group(&self) -> Option<&RoundGroupKey> {
        None
    }
    /// The folds this member's next bind performs. Members may share them;
    /// the recorder folds each distinct one once before members run.
    fn pending_folds(&self) -> PendingFolds<'_> {
        PendingFolds::default()
    }
    /// Tables this member's next bind folds that other members may share;
    /// the recorder folds each distinct table once before members run.
    fn shared_folds(&self) -> Vec<&dyn SharedFold> {
        Vec::new()
    }
    fn input_claim(&self) -> F128;
    /// Match the verifier's default for members without an audited source.
    fn absorbs_input(&self) -> bool {
        true
    }
    /// The output claims at the member's endpoint, read after its final bind.
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>>;
    fn append_output_claims(
        &self,
        wire: &[F128],
        _native_inc: Option<F128>,
        outputs: &mut Vec<F128>,
    ) -> Result<(), SumcheckError<F128>> {
        outputs.extend_from_slice(wire);
        Ok(())
    }
    /// Whether the member takes the batch's first rounds and leaves at the
    /// sent `c_native` (the verifier's [`PrefixExit`]). A batch's members are
    /// all prefix-exit members or none is.
    fn exits(&self) -> bool {
        false
    }
    /// The member's unweighted share of the fields a prefix-exit batch sends
    /// after `c_native`, at the member's exit point.
    #[cfg(not(target_os = "zkvm"))]
    fn exit_share(&self, _point: &[F128]) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(Vec::new())
    }
}

/// A hosted member after its host batch.
pub struct HostedOutcome {
    pub member: Box<dyn HostedProver>,
    /// The member's endpoint: the last rounds of the host point.
    pub point: Vec<F128>,
    pub coefficient: F128,
    /// The product of the zero-extension factors of the member's idle rounds.
    pub scale: F128,
    /// The member's unweighted final claim.
    pub final_claim: F128,
    pub output_claims: Vec<F128>,
    /// The `c_native` a prefix-exit batch sent, on each of its members.
    pub exit_claim: Option<F128>,
    /// The fields a prefix-exit batch sent after `c_native`, on each of its
    /// members.
    #[cfg(not(target_os = "zkvm"))]
    pub exit_fields: Vec<F128>,
}

impl HostedOutcome {
    /// The member's weight in the batch equation, `coefficient·scale`.
    pub fn weight(&self) -> F128 {
        self.coefficient * self.scale
    }

    /// The weighted final claim `coefficient·scale·final_claim`: what the verifier
    /// derives as the residual of a member that defers its final claim.
    pub fn residual(&self) -> F128 {
        self.weight() * self.final_claim
    }
}

/// A host batch's recorded proof and its hosted members' outcomes.
pub type HostedRecording<P> = (RecordedSumcheck<F128, P>, Vec<HostedOutcome>);

struct Hosted {
    member: Box<dyn HostedProver>,
    offset: usize,
    coefficient: F128,
    scale: F128,
    claim: F128,
    bind: Option<F128>,
    point: Vec<F128>,
}

impl Hosted {
    fn local_round(&self, round: usize) -> Option<usize> {
        round.checked_sub(self.offset)
    }

    /// Folds every column, shared-table level and table that `round`'s binds
    /// share once per challenge, so members that read the same one run
    /// concurrently without folding it twice. Keep the returned levels until
    /// every member has bound.
    fn fold_shared(hosted: &[Self], round: usize) -> Result<Vec<SharedFolds>, SumcheckError<F128>> {
        let pending = (hosted.iter())
            .filter(|hosted| hosted.local_round(round).is_some())
            .filter_map(|hosted| Some((hosted.bind?, &hosted.member)));
        let mut folds: Vec<(F128, PendingFolds<'_>, Vec<&dyn SharedFold>)> = Vec::new();
        for (challenge, member) in pending {
            let at = folds.iter().position(|(bind, ..)| *bind == challenge);
            let at = at.unwrap_or_else(|| {
                folds.push((challenge, PendingFolds::default(), Vec::new()));
                folds.len() - 1
            });
            folds[at].1.append(member.pending_folds());
            folds[at].2.extend(member.shared_folds());
        }
        (folds.into_iter())
            .map(|(challenge, pending, tables)| {
                let folded = pending.fold(challenge).map_err(SumcheckError::backend)?;
                let mut seen = HashSet::new();
                let tables: Vec<_> = (tables.into_iter())
                    .filter(|table| seen.insert(std::ptr::from_ref(*table).cast::<()>()))
                    .collect();
                tables.par_iter().for_each(|table| table.fold(challenge));
                Ok(folded)
            })
            .collect()
    }
}

enum HostedMessage {
    Input(usize, F128),
    Exit(F128),
}

impl<'a> HostedRecorder<StreamRecorder<'a>> {
    pub fn stream(recorder: StreamRecorder<'a>, members: Vec<Box<dyn HostedProver>>) -> Self {
        let mut hosted = Self::new(recorder, members);
        hosted.on_message = |recorder, message| match message {
            HostedMessage::Input(index, value) => recorder.send_input(index, value),
            HostedMessage::Exit(value) => recorder.send_exit(value),
        };
        hosted
    }
}

/// Records a native batch with its hosted members. The driver calls
/// [`Self::schedule`] after the native batching coefficients and
/// [`Self::finish_hosted`] in place of `finish`.
pub struct HostedRecorder<R> {
    inner: R,
    on_message: fn(&mut R, HostedMessage),
    hosted: Vec<Hosted>,
    /// The [`SerialGroups`] of `hosted`, fixed for the batch.
    serial: Option<SerialGroups>,
    /// Each member's round result in declaration order, reused every round.
    prepared: Vec<Result<Option<UnivariatePoly<F128>>, SumcheckError<F128>>>,
    messages: Vec<Option<UnivariatePoly<F128>>>,
    degrees: Vec<usize>,
    combined: Vec<F128>,
    native_offset: usize,
    head_scale: F128,
    round: usize,
    /// Whether the members are prefix-exit members.
    prefix: bool,
    /// The prefix-exit round, fixed by [`Self::schedule`].
    exit: Option<usize>,
    exit_claim: Option<F128>,
    /// The [`exit_fields`] sent after `c_native`.
    #[cfg(not(target_os = "zkvm"))]
    exit_fields: Vec<F128>,
}

impl<R> HostedRecorder<R> {
    pub fn new(inner: R, members: Vec<Box<dyn HostedProver>>) -> Self {
        let prefix = members.iter().any(|member| member.exits());
        let hosted: Vec<_> = members
            .into_iter()
            .map(|member| Hosted {
                claim: member.input_claim(),
                member,
                offset: 0,
                coefficient: F128::zero(),
                scale: F128::one(),
                bind: None,
                point: Vec::new(),
            })
            .collect();
        Self {
            inner,
            on_message: |_, _| {},
            serial: SerialGroups::of(&hosted),
            prepared: (0..hosted.len()).map(|_| Ok(None)).collect(),
            messages: Vec::with_capacity(hosted.len()),
            hosted,
            degrees: Vec::new(),
            combined: Vec::new(),
            native_offset: 0,
            head_scale: F128::one(),
            round: 0,
            prefix,
            exit: None,
            exit_claim: None,
            #[cfg(not(target_os = "zkvm"))]
            exit_fields: Vec::new(),
        }
    }
}

impl<R: SumcheckRecorder<F128>> HostedRecorder<R> {
    /// Fixes the enlarged window around the native batch and draws the hosted
    /// batching coefficients, which follow the native ones.
    pub fn schedule<T: FieldTranscript<F128>>(
        &mut self,
        native: &BatchPrelude<F128>,
        transcript: &mut T,
    ) -> Result<(), SumcheckError<F128>> {
        if self.hosted.is_empty() {
            return Ok(());
        }
        for hosted in &self.hosted {
            if hosted.member.num_rounds() != hosted.member.degrees().len() {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: hosted.member.degrees().len(),
                    got: hosted.member.num_rounds(),
                });
            }
        }
        let degrees = self
            .hosted
            .iter()
            .map(|hosted| hosted.member.degrees())
            .collect::<Vec<_>>();
        if self.prefix {
            if !self.hosted.iter().all(|hosted| hosted.member.exits()) {
                return Err(SumcheckError::backend(
                    VerifierError::StageClaimSumcheckFailed {
                        stage: "prefix-exit".to_owned(),
                        reason: "a prefix-exit batch hosts no tail member".to_owned(),
                    },
                ));
            }
            let schedule = PrefixExit::new(native.max_num_vars, native.max_degree, &degrees)
                .map_err(SumcheckError::backend)?;
            // A single trace claim can span several sources. Scaling those
            // members independently would require a target for each source.
            let alpha = transcript.challenge()?;
            for hosted in &mut self.hosted {
                hosted.coefficient = alpha;
            }
            self.exit = Some(schedule.exit());
            self.degrees = schedule.degrees().to_vec();
            return Ok(());
        }
        let schedule = HostSchedule::new(&boolean_rounds(native.degree_schedule()), &degrees)
            .map_err(|source| SumcheckError::Backend {
                source: Box::new(source),
            })?;
        for (hosted, offset) in self.hosted.iter_mut().zip(schedule.member_offsets()) {
            hosted.offset = offset;
            hosted.coefficient = transcript.challenge()?;
        }
        self.native_offset = schedule.native_offset();
        self.degrees = schedule.degrees().to_vec();
        debug_assert!(schedule.domains().iter().all(|&domain| domain == 2));
        Ok(())
    }

    pub(crate) fn record_native_head<T>(
        &mut self,
        claimed: F128,
        transcript: &mut T,
    ) -> Result<(), SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        while self.round < self.native_offset {
            let challenge = self.record(
                &idle_coefficients(claimed),
                BINARY_ROUND_ENCODING,
                transcript,
            )?;
            self.head_scale *= F128::one() - challenge;
        }
        Ok(())
    }

    /// Absorbs the hosted output claims after the native ones.
    pub fn finish_hosted<T>(
        self,
        outputs: &[F128],
        native_inc: Option<F128>,
        transcript: &mut T,
    ) -> Result<HostedRecording<R::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        if self.hosted.is_empty() {
            return Ok((self.inner.finish(outputs, transcript)?, Vec::new()));
        }
        if self.round != self.degrees.len() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.degrees.len(),
                got: self.round,
            });
        }
        let mut all = outputs.to_vec();
        let mut outcomes = Vec::with_capacity(self.hosted.len());
        for mut hosted in self.hosted {
            if let Some(bind) = hosted.bind {
                hosted.member.finish_rounds(bind)?;
            }
            let output_claims = hosted.member.output_claims()?;
            hosted
                .member
                .append_output_claims(&output_claims, native_inc, &mut all)?;
            outcomes.push(HostedOutcome {
                member: hosted.member,
                point: hosted.point,
                coefficient: hosted.coefficient,
                scale: hosted.scale,
                final_claim: hosted.claim,
                output_claims,
                exit_claim: self.exit_claim,
                #[cfg(not(target_os = "zkvm"))]
                exit_fields: self.exit_fields.clone(),
            });
        }
        Ok((self.inner.finish(&all, transcript)?, outcomes))
    }

    fn add_hosted(&mut self, combined: &mut Vec<F128>) -> Result<(), SumcheckError<F128>> {
        let round = self.round;
        let prepare = |hosted: &mut Hosted| {
            let Some(local) = hosted.local_round(round) else {
                return Ok(None);
            };
            let message = hosted
                .member
                .prove_round(hosted.bind, local, hosted.claim)?;
            let bound = hosted.member.degrees().get(local).copied().unwrap_or(0);
            let used = trimmed_len(message.coefficients());
            if used > bound + 1 {
                return Err(SumcheckError::DegreeBoundExceeded {
                    got: used - 1,
                    max: bound,
                });
            }
            let sum = message.evaluate(F128::zero()) + message.evaluate(F128::one());
            if sum != hosted.claim {
                return Err(SumcheckError::RoundCheckFailed {
                    round,
                    expected: hosted.claim,
                    actual: sum,
                });
            }
            Ok(Some(message))
        };
        let _folded = Hosted::fold_shared(&self.hosted, round)?;
        prepare_members(
            &mut self.hosted,
            self.serial.as_ref(),
            &mut self.prepared,
            prepare,
        );
        self.messages.clear();
        for (hosted, slot) in self.hosted.iter().zip(&mut self.prepared) {
            let message = std::mem::replace(slot, Ok(None))?;
            let weight = hosted.coefficient * hosted.scale;
            if let Some(message) = &message {
                add_scaled(combined, message.coefficients(), weight);
            } else {
                add_scaled(combined, &idle_coefficients(hosted.claim), weight);
            }
            self.messages.push(message);
        }
        Ok(())
    }

    /// Adds the hosted messages to the native contribution and records the round.
    fn record<T>(
        &mut self,
        native: &[F128],
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        let round = self.round;
        let &degree = self
            .degrees
            .get(round)
            .ok_or(SumcheckError::WrongNumberOfRounds {
                expected: self.degrees.len(),
                got: round + 1,
            })?;
        let mut combined = std::mem::take(&mut self.combined);
        combined.clear();
        if self.head_scale == F128::one() {
            combined.extend_from_slice(native);
        } else {
            add_scaled(&mut combined, native, self.head_scale);
        }
        if self.exit.is_none_or(|exit| round < exit) {
            self.add_hosted(&mut combined)?;
        }
        combined.truncate(trimmed_len(&combined).max(1));
        let polynomial = UnivariatePoly::new(combined);
        let challenge =
            self.inner
                .absorb_round_with_encoding(&polynomial, degree, encoding, transcript)?;
        self.combined = polynomial.into_coefficients();
        let idle_scale = F128::one() - challenge;
        for (hosted, message) in self.hosted.iter_mut().zip(self.messages.drain(..)) {
            match message {
                None => hosted.scale *= idle_scale,
                Some(message) => {
                    hosted.claim = message.evaluate(challenge);
                    hosted.bind = Some(challenge);
                    hosted.point.push(challenge);
                }
            }
        }
        self.round += 1;
        Ok(challenge)
    }
}

/// `Σ_m w_m f_m` over each member's weight `w_m` and exit share `f_m`: the
/// fields a prefix-exit batch sends after `c_native`.
#[cfg(not(target_os = "zkvm"))]
pub fn exit_fields<'a>(shares: impl IntoIterator<Item = (F128, &'a Vec<F128>)>) -> Vec<F128> {
    let mut fields = Vec::new();
    for (weight, share) in shares {
        fields.resize(fields.len().max(share.len()), F128::zero());
        for (field, &value) in fields.iter_mut().zip(share) {
            *field += weight * value;
        }
    }
    fields
}

impl<R: SumcheckRecorder<F128>> SumcheckRecorder<F128> for HostedRecorder<R> {
    type Proof = R::Proof;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        self.inner.absorb_input_claims(claims, transcript);
        // Prefix members use the previously bound source endpoints.
        if !self.prefix {
            for (i, hosted) in self.hosted.iter().enumerate() {
                if hosted.member.absorbs_input() {
                    let claim = hosted.member.input_claim();
                    (self.on_message)(
                        &mut self.inner,
                        HostedMessage::Input(claims.len() + i, claim),
                    );
                    transcript.append(&claim);
                }
            }
        }
    }

    fn absorb_round<T>(
        &mut self,
        native: &UnivariatePoly<F128>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.absorb_round_with_encoding(native, degree, BINARY_ROUND_ENCODING, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        native: &UnivariatePoly<F128>,
        degree: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        if self.hosted.is_empty() {
            return self
                .inner
                .absorb_round_with_encoding(native, degree, encoding, transcript);
        }
        if self.round == 0 && self.native_offset != 0 {
            let claimed = native.evaluate(F128::zero()) + native.evaluate(F128::one());
            self.record_native_head(claimed, transcript)?;
        }
        let challenge = self.record(native.coefficients(), encoding, transcript)?;
        if self.exit == Some(self.round) {
            // `c_native`, absorbed before the next round.
            let exit_claim = native.evaluate(challenge);
            (self.on_message)(&mut self.inner, HostedMessage::Exit(exit_claim));
            transcript.append(&exit_claim);
            self.exit_claim = Some(exit_claim);
            #[cfg(not(target_os = "zkvm"))]
            {
                let shares = (self.hosted.iter())
                    .map(|hosted| hosted.member.exit_share(&hosted.point))
                    .collect::<Result<Vec<_>, _>>()?;
                let weights = (self.hosted.iter()).map(|hosted| hosted.coefficient * hosted.scale);
                self.exit_fields = exit_fields(weights.zip(&shares));
                for field in &self.exit_fields {
                    (self.on_message)(&mut self.inner, HostedMessage::Exit(*field));
                    transcript.append(field);
                }
            }
        }
        Ok(challenge)
    }

    fn finish<T>(
        self,
        outputs: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.finish_hosted(outputs, None, transcript)
            .map(|(recorded, _)| recorded)
    }
}

fn idle_coefficients(claim: F128) -> [F128; 2] {
    [claim, F128::zero() - claim]
}

fn add_scaled(target: &mut Vec<F128>, terms: &[F128], weight: F128) {
    if target.len() < terms.len() {
        target.resize(terms.len(), F128::zero());
    }
    for (slot, &term) in target.iter_mut().zip(terms) {
        *slot += weight * term;
    }
}

fn trimmed_len(coefficients: &[F128]) -> usize {
    coefficients
        .iter()
        .rposition(|coefficient| !coefficient.is_zero())
        .map_or(0, |last| last + 1)
}

/// Members that share a [`HostedProver::serial_group`], made contiguous by a
/// fixed in-place permutation. Groups run in parallel; each group runs serially
/// in declaration order.
struct SerialGroups {
    /// Swaps that take declaration order to group order; undone in reverse.
    swaps: Vec<(usize, usize)>,
    /// One past each group's last position in group order.
    ends: Vec<usize>,
}

impl SerialGroups {
    /// `None` when no two members share a group.
    fn of(members: &[Hosted]) -> Option<Self> {
        let mut leaders: Vec<usize> = Vec::with_capacity(members.len());
        for (index, member) in members.iter().enumerate() {
            let key = member.member.serial_group();
            let earlier = (members.iter().zip(&leaders))
                .find(|(earlier, _)| key.is_some() && earlier.member.serial_group() == key);
            leaders.push(earlier.map_or(index, |(_, &leader)| leader));
        }
        if leaders
            .iter()
            .enumerate()
            .all(|(index, &leader)| leader == index)
        {
            return None;
        }
        let mut order: Vec<usize> = (0..members.len()).collect();
        order.sort_by_key(|&index| leaders[index]);
        let ends = (1..=order.len())
            .filter(|&end| {
                order
                    .get(end)
                    .is_none_or(|&next| leaders[next] != leaders[order[end - 1]])
            })
            .collect();
        let mut at: Vec<usize> = (0..members.len()).collect();
        let mut held: Vec<usize> = (0..members.len()).collect();
        let mut swaps = Vec::new();
        for (position, &index) in order.iter().enumerate() {
            let from = at[index];
            if from != position {
                swaps.push((position, from));
                at[held[position]] = from;
                at[index] = position;
                held.swap(position, from);
            }
        }
        Some(Self { swaps, ends })
    }
}

/// Writes `prepare` of each member to its declaration position in `out`.
fn prepare_members<T: Send>(
    members: &mut [Hosted],
    groups: Option<&SerialGroups>,
    out: &mut [T],
    prepare: impl Fn(&mut Hosted) -> T + Sync,
) {
    let Some(groups) = groups else {
        (members.par_iter_mut().zip(out.par_iter_mut()))
            .for_each(|(member, slot)| *slot = prepare(member));
        return;
    };
    for &(a, b) in &groups.swaps {
        members.swap(a, b);
    }
    prepare_groups(members, out, &groups.ends, 0, &prepare);
    for &(a, b) in groups.swaps.iter().rev() {
        members.swap(a, b);
        out.swap(a, b);
    }
}

fn prepare_groups<T: Send>(
    members: &mut [Hosted],
    out: &mut [T],
    ends: &[usize],
    start: usize,
    prepare: &(impl Fn(&mut Hosted) -> T + Sync),
) {
    let mid = ends.len() / 2;
    let Some(&split) = mid.checked_sub(1).and_then(|last| ends.get(last)) else {
        for (member, slot) in members.iter_mut().zip(out) {
            *slot = prepare(member);
        }
        return;
    };
    let (left, right) = members.split_at_mut(split - start);
    let (left_out, right_out) = out.split_at_mut(split - start);
    let (left_ends, right_ends) = ends.split_at(mid);
    rayon::join(
        || prepare_groups(left, left_out, left_ends, start, prepare),
        || prepare_groups(right, right_out, right_ends, split, prepare),
    );
}

#[cfg(test)]
mod tests;
