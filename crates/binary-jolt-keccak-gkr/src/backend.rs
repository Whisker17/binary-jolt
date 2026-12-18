//! Native prover kernels behind the host transcript schedule.

use binary_jolt_transcript::schedule::{
    run_host_segment, Error as ScheduleError, Failure, Op, OpSink, Output, ProducerInputs,
    Reduction, RoundMessage, RunRecords, Values,
};
use core::error::Error as StdError;
use core::fmt::{Display, Formatter};
use core::ops::Range;
use jolt_field::{Field, One};
use jolt_transcript::{FieldTranscript, ProverTranscript};

use crate::keccak::BITS;
use crate::open::{self, OpeningRounds};
use crate::power::PowerField;
use crate::primitives::multilinear::{dot, poly_eval};
use crate::protocol::{mu_at, Claim};
use crate::prover::{CpuBackend, PositionRounds};
use crate::schedule::{gkr_schedule, Computed, GkrSchedule, Phase, TranscriptPolicy};
use crate::{
    claims, first, BoundaryView, Claims, Opening, OutputClaim, ProveError, Shape, Witness, F128,
};

/// Proof messages, the reduced openings, and the schedule's transcript records.
pub type TranscriptProof = (Vec<F128>, Claims, RunRecords);

/// A native reduction failure or a failure of its execution backend.
#[derive(Debug)]
pub enum BackendError<E> {
    /// The native reduction rejected the shape or a challenge.
    Prove(ProveError),
    /// A kernel, allocation, or transfer failed.
    Backend(E),
}

impl<E: Display> Display for BackendError<E> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Prove(error) => write!(f, "{error}"),
            Self::Backend(error) => write!(f, "{error}"),
        }
    }
}

impl<E: StdError + 'static> StdError for BackendError<E> {}

/// A product challenge whose full extension-field degree has been checked.
/// The CPU backend also reuses the precomputed power basis.
pub struct LayerChallenge {
    pub(crate) field: PowerField,
    value: F128,
    kappa: F128,
    instances: [F128; 16],
}

impl LayerChallenge {
    /// The sampled product-polynomial evaluation point.
    #[must_use]
    pub fn value(&self) -> F128 {
        self.value
    }
    /// The embedding of all sixteen ones evaluated at this challenge.
    #[must_use]
    pub fn kappa(&self) -> F128 {
        self.kappa
    }
    /// The canonical weights of the sixteen instances in an RMFE pack.
    #[must_use]
    pub fn instance_weights(&self) -> &[F128; 16] {
        &self.instances
    }
}

/// The evaluations needed to reconstruct one factored equality round.
#[derive(Clone, Copy, Debug)]
pub enum RoundEvaluations {
    /// Values at zero, infinity and one, in that order.
    Full([F128; 3]),
    /// The evaluation at one is recovered from the current claim. This is
    /// valid only when the current incoming equality coordinate is nonzero.
    ZeroInfinity {
        /// Evaluation at zero.
        zero: F128,
        /// Leading coefficient, the evaluation at infinity.
        infinity: F128,
    },
}

/// Executes the trace-sized kernels while the prover retains transcript control.
/// Arrays use standard polynomial-basis field elements and low-first coordinates.
pub trait ProverBackend {
    /// A fallible execution operation's error.
    type Error;
    /// The admitted batch and segmentation.
    fn shape(&self) -> Shape;
    /// All padded committed slots, as words evaluated at an instance point.
    ///
    /// # Errors
    /// Returns the backend execution error if the evaluation fails.
    fn middle_words(&mut self, instance: &[F128]) -> Result<Vec<F128>, Self::Error>;
    /// The 47 product-polynomial coefficients for one layer's claim. Retains
    /// `weights` for the subsequent rounds of that layer.
    ///
    /// # Errors
    /// Returns the backend execution error if the layer reduction fails.
    fn products(
        &mut self,
        step: usize,
        point: &[F128],
        weights: &[F128],
    ) -> Result<[F128; 47], Self::Error>;
    /// Evaluates RMFE embeddings at the challenge and prepares the pack/segment table.
    ///
    /// # Errors
    /// Returns the backend execution error if preparing the table fails.
    fn prepare_layer(&mut self, step: usize, challenge: LayerChallenge) -> Result<(), Self::Error>;
    /// The weighted quadratic at zero, infinity and one. `later` contains the
    /// incoming coordinates after the current pack/segment variable.
    ///
    /// # Errors
    /// Returns the backend execution error if reducing the current table fails.
    fn round(&mut self, later: &[F128]) -> Result<RoundEvaluations, Self::Error>;
    /// Binds the leading table variable at `rho`.
    ///
    /// # Errors
    /// Returns the backend execution error if binding the table fails.
    fn bind(&mut self, rho: F128) -> Result<(), Self::Error>;
    /// The 1600 position values after all pack/segment coordinates are bound.
    ///
    /// # Errors
    /// Returns the backend execution error if obtaining the endpoint fails.
    fn finish_layer(&mut self) -> Result<Vec<F128>, Self::Error>;
    /// Committed bits folded at a pack point, retaining sixteen low instances:
    /// entry `(instance + 16 * slot) * 64 + bit`.
    ///
    /// # Errors
    /// Returns the backend execution error if folding the committed inputs fails.
    fn fold_inputs(&mut self, pack: &[F128]) -> Result<Vec<F128>, Self::Error>;
}

impl<B: BoundaryView> Witness<B> {
    /// Prepare the same CPU kernels used by the standalone native reduction.
    ///
    /// # Errors
    /// Returns an error if the packed tables do not fit in address space.
    pub fn cpu_backend(&self) -> Result<CpuBackend<'_, B>, ProveError> {
        CpuBackend::new(self)
    }
}

/// Unit-vector RMFE embeddings, used to configure a native execution backend.
#[must_use]
pub fn rmfe_embedding() -> [u32; 16] {
    crate::rmfe::RMFE.emb
}

/// Prove with the selected kernels and the caller's transcript policy.
///
/// # Errors
/// Returns a schedule, reduction or backend error. Discard a failed transcript.
pub fn prove_with_backend<T: FieldTranscript<F128> + ProverTranscript, B: ProverBackend>(
    transcript: &mut T,
    backend: &mut B,
    output: &OutputClaim,
    policy: TranscriptPolicy,
) -> Result<TranscriptProof, BackendError<B::Error>> {
    let schedule = gkr_schedule(backend.shape(), policy)
        .map_err(|error| BackendError::Prove(ProveError::Schedule(error)))?;
    schedule.prove_with_backend(transcript, backend, output)
}

impl GkrSchedule {
    fn admit(&self, shape: Shape, output: &OutputClaim) -> Result<(), ProveError> {
        if output.instance.len() != self.shape.n_log() {
            return Err(ProveError::InstanceLength);
        }
        if shape != self.shape {
            return Err(ProveError::Schedule(ScheduleError {
                op_index: 0,
                kind: Failure::TableShape,
            }));
        }
        Ok(())
    }

    /// Execute with CPU kernels and return messages, claims and transcript records.
    ///
    /// # Errors
    /// Returns a shape, reduction or schedule error. Discard a failed transcript.
    pub fn prove<T: FieldTranscript<F128> + ProverTranscript>(
        &self,
        transcript: &mut T,
        witness: &Witness<impl BoundaryView>,
        output: &OutputClaim,
    ) -> Result<TranscriptProof, ProveError> {
        self.admit(witness.shape(), output)?;
        self.prove_with_backend(transcript, &mut witness.cpu_backend()?, output)
            .map_err(|error| match error {
                BackendError::Prove(error) | BackendError::Backend(error) => error,
            })
    }

    /// Execute with caller-supplied kernels and return the transcript records.
    ///
    /// # Errors
    /// Returns a shape, reduction, schedule or backend error. Discard a failed transcript.
    pub fn prove_with_backend<T: FieldTranscript<F128> + ProverTranscript, B: ProverBackend>(
        &self,
        transcript: &mut T,
        backend: &mut B,
        output: &OutputClaim,
    ) -> Result<TranscriptProof, BackendError<B::Error>> {
        self.prove_with_backend_stream(transcript, backend, output, None)
    }

    /// Run every layer and both boundary openings on the caller's output.
    ///
    /// # Errors
    /// Returns a shape, reduction, schedule or backend error. Discard a failed transcript.
    pub fn prove_with_backend_stream<
        T: FieldTranscript<F128> + ProverTranscript,
        B: ProverBackend,
    >(
        &self,
        transcript: &mut T,
        backend: &mut B,
        output: &OutputClaim,
        wire: Option<&mut Output>,
    ) -> Result<TranscriptProof, BackendError<B::Error>> {
        let mut claim = self.prove_head_stream(transcript, backend, output, wire)?;
        for _ in 0..self.shape.depth() {
            claim.prove_layer(transcript)?;
        }
        claim.prove_tail(transcript)
    }

    /// Runs the transcript through the prologue and returns the caller's claim state.
    ///
    /// # Errors
    /// Returns a shape, schedule or backend error. Discard a failed transcript.
    pub fn prove_head<'a, T: FieldTranscript<F128> + ProverTranscript, B: ProverBackend>(
        &'a self,
        transcript: &mut T,
        backend: &'a mut B,
        output: &'a OutputClaim,
    ) -> Result<ProvingClaim<'a, B>, BackendError<B::Error>> {
        self.prove_head_stream(transcript, backend, output, None)
    }

    /// Emits scheduled messages into the enclosing proof between shared ticks.
    ///
    /// # Errors
    /// Returns a shape, schedule or backend error. Discard a failed transcript.
    pub fn prove_head_stream<'a, T: FieldTranscript<F128> + ProverTranscript, B: ProverBackend>(
        &'a self,
        transcript: &mut T,
        backend: &'a mut B,
        output: &'a OutputClaim,
        wire: Option<&'a mut Output>,
    ) -> Result<ProvingClaim<'a, B>, BackendError<B::Error>> {
        self.admit(backend.shape(), output)
            .map_err(BackendError::Prove)?;
        let fields = [self.shape.n_log(), self.shape.depth()].map(|n| F128::from_raw(n as u128));
        let values = Values::new(
            fields
                .into_iter()
                .chain(output.lanes)
                .chain(output.instance.iter().copied())
                .map(Some)
                .chain(std::iter::repeat(None))
                .take(self.fields.len()),
            Vec::new(),
        );
        let driver = Driver {
            backend,
            schedule: self,
            output,
            error: None,
            final_claims: None,
            claim: None,
            middle_opening: None,
            product: [F128::default(); 47],
            kappa: F128::default(),
            pack_value: F128::default(),
            point: Vec::new(),
            position: None,
            opening: None,
            input_tables: None,
            input_point: Vec::new(),
            messages: Vec::with_capacity(self.shape.proof_len_with_ticks(self.ticked)),
        };
        let mut claim = ProvingClaim {
            wire,
            driver,
            values,
            reduction: Reduction::default(),
            records: RunRecords::default(),
            layer: 0,
            eq_prefix: F128::one(),
            cofactor: [F128::default(); 3],
        };
        let end = claim.boundary(0)?;
        claim.run(transcript, 0..end)?;
        if self.shape.segments() == 1 {
            let _ = claim.driver.initial(&claim.values).map_err(|kind| {
                claim.execution_error(ScheduleError {
                    op_index: end,
                    kind,
                })
            })?;
        }
        Ok(claim)
    }
}

/// The prover state between the Keccak GKR head, layers and tail.
pub struct ProvingClaim<'a, B: ProverBackend> {
    wire: Option<&'a mut Output>,
    driver: Driver<'a, B>,
    values: Values,
    reduction: Reduction,
    records: RunRecords,
    layer: usize,
    eq_prefix: F128,
    cofactor: [F128; 3],
}

impl<B: ProverBackend> ProvingClaim<'_, B> {
    /// Current completed layer index (`0..=depth()`).
    #[must_use]
    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Borrow the common output for the other member of an interleaved layer.
    pub fn wire(&mut self) -> Option<&mut Output> {
        self.wire.as_deref_mut()
    }

    /// During the joint sumcheck, the recorder writes both members' rounds.
    /// The backend only evaluates and binds its polynomials during that interval.
    pub fn joint_rounds<R>(&mut self, run: impl FnOnce(&mut Self, Option<&mut Output>) -> R) -> R {
        let mut wire = self.wire.take();
        let result = run(self, wire.as_deref_mut());
        self.wire = wire;
        result
    }

    #[cfg(test)]
    pub(crate) fn layer_claim(&self) -> Option<&Claim> {
        self.driver.claim.as_ref()
    }

    fn missing_operation(&self) -> BackendError<B::Error> {
        BackendError::Prove(ProveError::Schedule(ScheduleError {
            op_index: self.driver.schedule.schedule().ops().len(),
            kind: Failure::MissingRecord,
        }))
    }

    fn boundary(&self, index: usize) -> Result<usize, BackendError<B::Error>> {
        self.driver
            .schedule
            .boundaries
            .get(index)
            .copied()
            .ok_or_else(|| self.missing_operation())
    }

    fn run<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        transcript: &mut T,
        range: Range<usize>,
    ) -> Result<(), BackendError<B::Error>> {
        run_host_segment(
            self.driver.schedule.schedule(),
            range,
            transcript,
            &mut self.values,
            &mut self.driver,
            (&mut self.reduction, &mut self.records),
            self.wire.as_deref_mut(),
        )
        .map_err(|error| self.execution_error(error))
    }

    fn execution_error(&mut self, error: ScheduleError) -> BackendError<B::Error> {
        self.driver
            .error
            .take()
            .unwrap_or(BackendError::Prove(ProveError::Schedule(error)))
    }

    /// Runs the next layer and updates the claim in place.
    ///
    /// # Errors
    /// Returns a schedule or backend error. Discard a failed transcript.
    pub fn prove_layer<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        transcript: &mut T,
    ) -> Result<(), BackendError<B::Error>> {
        let part = self.layer * GkrSchedule::LAYER_PARTS;
        let start = self.boundary(part)?;
        let end = self.boundary(part + GkrSchedule::LAYER_PARTS)?;
        self.run(transcript, start..end)?;
        self.layer += 1;
        Ok(())
    }

    /// Run a shared layer's product prologue and return its claim and batch weights.
    ///
    /// # Errors
    /// Returns a schedule, reduction or backend error.
    pub fn tick_prologue<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        transcript: &mut T,
    ) -> Result<(F128, [F128; 2]), BackendError<B::Error>> {
        let part = self.layer * GkrSchedule::LAYER_PARTS;
        let start = self.boundary(part)?;
        let end = self.boundary(part + 1)?;
        let into = end
            .checked_sub(1)
            .and_then(|index| self.driver.schedule.schedule().ops().get(index))
            .and_then(|op| match op {
                Op::Squeeze { into } if into.len == 2 => Some(*into),
                _ => None,
            })
            .ok_or_else(|| self.missing_operation())?;
        self.run(transcript, start..end)?;
        let coefficients = self
            .values
            .read(into)
            .ok()
            .and_then(|values| values.try_into().ok())
            .ok_or_else(|| self.missing_operation())?;
        self.eq_prefix = F128::one();
        Ok((self.driver.pack_value, coefficients))
    }

    /// Bind the previous external round and produce the next ordinary or factored polynomial.
    ///
    /// # Errors
    /// Returns a schedule or backend error.
    #[expect(
        clippy::type_complexity,
        reason = "shared rounds carry coefficients and an optional linear equality factor"
    )]
    pub fn tick_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<([F128; 4], Option<(F128, F128)>), BackendError<B::Error>> {
        self.tick_round_inner(bind, round)
            .map_err(|kind| self.execution_error(ScheduleError { op_index: 0, kind }))
    }

    #[expect(
        clippy::type_complexity,
        reason = "the kernel returns coefficients and an optional linear equality factor"
    )]
    fn tick_round_inner(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<([F128; 4], Option<(F128, F128)>), Failure> {
        if let Some(rho) = bind {
            self.bind_tick_round(round.checked_sub(1).ok_or(Failure::Sink)?, rho)?;
        }
        let y_vars = self.driver.schedule.shape.y_vars();
        if round < y_vars {
            let tau = self.driver.pack_coordinate(round)?;
            self.cofactor = self.driver.pack_coefficients(round)?;
            let [a, b, c] = self.cofactor;
            let prefix = self.eq_prefix;
            Ok((
                [a, b, c, F128::default()],
                Some((prefix * (F128::one() + tau), prefix * tau)),
            ))
        } else {
            if round == y_vars {
                self.driver.begin_position()?;
            }
            let coefficients = self
                .driver
                .position
                .as_ref()
                .ok_or(Failure::Sink)?
                .coefficients();
            Ok((coefficients.map(|c| c * self.eq_prefix), None))
        }
    }

    fn bind_tick_round(&mut self, round: usize, rho: F128) -> Result<(), Failure> {
        if round < self.driver.schedule.shape.y_vars() {
            let tau = self.driver.pack_coordinate(round)?;
            self.eq_prefix *= F128::one() + tau + rho;
            self.driver.bind_pack(&self.cofactor, rho)
        } else {
            self.driver
                .position
                .as_mut()
                .ok_or(Failure::Sink)?
                .bind(rho);
            Ok(())
        }
    }

    /// Bind the shared member's last round.
    ///
    /// # Errors
    /// Returns an error if the layer position is missing.
    pub fn bind_tick_terminal(&mut self, rho: F128) -> Result<(), BackendError<B::Error>> {
        self.bind_tick_round(self.driver.schedule.shape.layer_rounds() - 1, rho)
            .map_err(|kind| self.execution_error(ScheduleError { op_index: 0, kind }))
    }

    /// Absorb the completed shared member's terminal openings.
    ///
    /// # Errors
    /// Returns an error if the terminal values are missing.
    pub fn tick_terminals<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        transcript: &mut T,
    ) -> Result<(), BackendError<B::Error>> {
        let part = self.layer * GkrSchedule::LAYER_PARTS;
        self.run(
            transcript,
            self.boundary(part + 2)?..self.boundary(part + 3)?,
        )
    }

    /// Draw beta and advance the claim after the shared member's terminal absorb.
    ///
    /// # Errors
    /// Returns a transcript error.
    pub fn tick_beta<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        transcript: &mut T,
    ) -> Result<(), BackendError<B::Error>> {
        let part = self.layer * GkrSchedule::LAYER_PARTS;
        self.run(
            transcript,
            self.boundary(part + 3)?..self.boundary(part + GkrSchedule::LAYER_PARTS)?,
        )?;
        self.layer += 1;
        Ok(())
    }

    /// Opens the boundary claims after all layers have run.
    ///
    /// # Errors
    /// Returns a schedule or backend error. Discard a failed transcript.
    pub fn prove_tail<T: FieldTranscript<F128> + ProverTranscript>(
        mut self,
        transcript: &mut T,
    ) -> Result<TranscriptProof, BackendError<B::Error>> {
        if self.layer != self.driver.schedule.shape.depth() {
            return Err(self.missing_operation());
        }
        let start = self.boundary(self.layer * GkrSchedule::LAYER_PARTS)?;
        let end = self.driver.schedule.schedule().ops().len();
        self.run(transcript, start..end)?;
        let claims = self
            .driver
            .final_claims
            .take()
            .ok_or_else(|| self.missing_operation())?;
        Ok((self.driver.messages, claims, self.records))
    }
}

struct Driver<'a, B: ProverBackend> {
    backend: &'a mut B,
    schedule: &'a GkrSchedule,
    output: &'a OutputClaim,
    error: Option<BackendError<B::Error>>,
    final_claims: Option<Claims>,
    claim: Option<Claim>,
    middle_opening: Option<Opening>,
    product: [F128; 47],
    kappa: F128,
    pack_value: F128,
    point: Vec<F128>,
    position: Option<PositionRounds>,
    opening: Option<OpeningRounds>,
    input_tables: Option<(Vec<F128>, Vec<F128>)>,
    input_point: Vec<F128>,
    messages: Vec<F128>,
}

impl<B: ProverBackend> Driver<'_, B> {
    fn fail(&mut self, error: BackendError<B::Error>) -> Failure {
        self.error = Some(error);
        Failure::Sink
    }

    fn initial(&mut self, values: &Values) -> Result<F128, Failure> {
        let shape = self.schedule.shape;
        let challenges = values.read(self.schedule.initial)?;
        let (segment, lanes) = challenges.split_at(shape.seg_log());
        let mut initial = first(shape, self.output, segment, lanes);
        let words = tracing::info_span!("Middle")
            .in_scope(|| self.backend.middle_words(&self.output.instance))
            .map_err(|error| self.fail(BackendError::Backend(error)))?;
        if words.len() != 1 << shape.slot_log() {
            return Err(self.fail(BackendError::Prove(ProveError::Memory)));
        }
        let weights = open::word_weights(shape, &initial);
        let value = dot(&words, &weights);
        if shape.segments() > 1 {
            self.opening = Some(OpeningRounds::new(words, weights, 1, F128::one(), value));
        }
        initial.value += value;
        self.claim = Some(initial);
        Ok(value)
    }

    fn init_claim(&mut self, phase: Phase, challenge: Option<F128>) -> Result<F128, Failure> {
        match phase {
            Phase::Product { layer } => {
                let s = challenge.ok_or(Failure::UnsetValue)?;
                let Some(field) = PowerField::new(s) else {
                    return Err(self.fail(BackendError::Prove(ProveError::SubfieldChallenge)));
                };
                let instances = mu_at(s);
                self.kappa = instances.iter().copied().sum();
                self.backend
                    .prepare_layer(
                        layer,
                        LayerChallenge {
                            field,
                            value: s,
                            kappa: self.kappa,
                            instances,
                        },
                    )
                    .map_err(|error| self.fail(BackendError::Backend(error)))?;
                let claim = self.claim.as_mut().ok_or(Failure::Sink)?;
                claim.mu = instances;
                self.pack_value = poly_eval(&self.product, s);
                Ok(self.pack_value)
            }
            Phase::InputPack { round: 0 } => {
                let shape = self.schedule.shape;
                let claim = self.claim.as_ref().ok_or(Failure::Sink)?;
                let pack = claim.point.get(..shape.pack_vars()).ok_or(Failure::Sink)?;
                let folded = self.backend.fold_inputs(pack);
                let folded = folded.map_err(|error| self.fail(BackendError::Backend(error)))?;
                if folded.len() != (16 * 64) << shape.slot_log() {
                    return Err(self.fail(BackendError::Prove(ProveError::Memory)));
                }
                let claim = self.claim.as_ref().ok_or(Failure::Sink)?;
                let weights = open::slot_weights(shape, claim, 0, shape.segments());
                self.opening = Some(open::input_pack_rounds(shape, claim, &folded, &weights));
                self.input_tables = Some((folded, weights));
                Ok(claim.value)
            }
            _ => Err(Failure::Sink),
        }
    }

    fn message(&mut self, phase: Phase, index: usize, values: &Values) -> Result<F128, Failure> {
        let field = match phase {
            Phase::FirstScalar => self.initial(values)?,
            Phase::Product { layer } => {
                if index == 0 {
                    let claim = self.claim.as_ref().ok_or(Failure::Sink)?;
                    self.product = tracing::info_span!("Product")
                        .in_scope(|| self.backend.products(layer, &claim.point, &claim.weights))
                        .map_err(|error| self.fail(BackendError::Backend(error)))?;
                }
                self.product.get(index).copied().ok_or(Failure::Sink)?
            }
            Phase::Terminal { .. } => self
                .position
                .as_ref()
                .and_then(|position| position.terminal(index))
                .ok_or(Failure::Sink)?,
            Phase::MiddleWord | Phase::Slices => {
                let opening = self.opening.as_ref().ok_or(Failure::Sink)?;
                let value = opening.a.get(index).copied().ok_or(Failure::Sink)?;
                if phase == Phase::MiddleWord {
                    self.middle_opening = Some(claims::word_claim(
                        [&self.output.instance[..], &opening.point].concat(),
                        value,
                    ));
                }
                value
            }
            _ => return Err(Failure::Sink),
        };
        self.messages.push(field);
        Ok(field)
    }

    fn pack_coefficients(&mut self, index: usize) -> Result<[F128; 3], Failure> {
        let point = &self.claim.as_ref().ok_or(Failure::Sink)?.point;
        let (&incoming, later) = point
            .get(index..)
            .and_then(<[F128]>::split_first)
            .ok_or(Failure::Sink)?;
        let evaluations = self
            .backend
            .round(later)
            .map_err(|error| self.fail(BackendError::Backend(error)))?;
        Ok(match evaluations {
            RoundEvaluations::Full([zero, infinity, one]) => {
                [zero, zero + one + infinity, infinity]
            }
            RoundEvaluations::ZeroInfinity { zero, infinity } => {
                let inverse = incoming
                    .inverse()
                    .ok_or_else(|| self.fail(BackendError::Prove(ProveError::MissingRoundOne)))?;
                [
                    zero,
                    (self.pack_value + zero) * inverse + infinity,
                    infinity,
                ]
            }
        })
    }

    fn pack_coordinate(&self, round: usize) -> Result<F128, Failure> {
        self.claim
            .as_ref()
            .and_then(|claim| claim.point.get(round))
            .copied()
            .ok_or(Failure::Sink)
    }

    fn bind_pack(&mut self, coefficients: &[F128; 3], rho: F128) -> Result<(), Failure> {
        self.pack_value = poly_eval(coefficients, rho);
        self.point.push(rho);
        self.backend
            .bind(rho)
            .map_err(|error| self.fail(BackendError::Backend(error)))
    }

    fn begin_position(&mut self) -> Result<(), Failure> {
        let standard = self
            .backend
            .finish_layer()
            .map_err(|error| self.fail(BackendError::Backend(error)))?;
        if standard.len() != BITS {
            return Err(self.fail(BackendError::Prove(ProveError::Memory)));
        }
        let claim = self.claim.as_ref().ok_or(Failure::Sink)?;
        self.position = Some(PositionRounds::new(claim, self.kappa, standard));
        Ok(())
    }

    fn claims(&mut self, values: &Values) -> Result<Claims, Failure> {
        let opening = self.opening.as_ref().ok_or(Failure::Sink)?;
        let rho = values.read(self.schedule.slices)?;
        let initial = values.read(self.schedule.initial)?;
        Ok(Claims {
            middle: self.middle_opening.take(),
            inputs: claims::slice_at(
                [&self.input_point[..], &opening.point].concat(),
                &opening.a,
                rho,
            ),
            output: claims::output_claim(self.output, &initial[self.schedule.shape.seg_log()..]),
        })
    }
}

impl<B: ProverBackend> OpSink for Driver<'_, B> {
    fn computed_field(&mut self, slot: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        match self
            .schedule
            .fields
            .get(slot as usize)
            .copied()
            .flatten()
            .ok_or(Failure::Sink)?
        {
            Computed::Message { phase, index } => self.message(phase, index, inputs.values),
            Computed::Claim { phase, challenge } => self.init_claim(
                phase,
                challenge
                    .map(|slot| inputs.values.read_field(slot))
                    .transpose()?,
            ),
        }
    }

    fn round_message(
        &mut self,
        round: u32,
        _: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let phase = self
            .schedule
            .tasks
            .get(round as usize)
            .ok_or(Failure::Sink)?
            .phase;
        let (coefficients, omit): (&[F128], usize) = match phase {
            Phase::PackSegment { round, .. } => (&self.pack_coefficients(round)?, 0),
            Phase::Position { round, .. } => {
                if round == 0 {
                    self.begin_position()?;
                }
                (
                    &self.position.as_ref().ok_or(Failure::Sink)?.coefficients(),
                    1,
                )
            }
            Phase::MiddleRound { .. } | Phase::InputPack { .. } | Phase::InputSlot { .. } => {
                if matches!(phase, Phase::InputSlot { round: 0 }) {
                    let low = self.opening.take().ok_or(Failure::Sink)?;
                    let (folded, weights) = self.input_tables.take().ok_or(Failure::Sink)?;
                    let shape = self.schedule.shape;
                    let pack = self
                        .claim
                        .as_ref()
                        .and_then(|claim| claim.point.get(..shape.pack_vars()))
                        .ok_or(Failure::Sink)?;
                    self.input_point = [&low.point, pack].concat();
                    self.opening = Some(open::input_slot_rounds(shape, &folded, weights, &low));
                }
                (
                    &self.opening.as_ref().ok_or(Failure::Sink)?.coefficients(),
                    1,
                )
            }
            _ => return Err(Failure::Sink),
        };
        let compressed: Vec<_> = coefficients
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, coefficient)| (index != omit).then_some(coefficient))
            .collect();
        self.messages.extend(&compressed);
        Ok(RoundMessage {
            compressed,
            omitted: coefficients[omit],
        })
    }

    fn compute(&mut self, task: u32, inputs: ProducerInputs<'_>) -> Result<(), Failure> {
        let task = self
            .schedule
            .tasks
            .get(task as usize)
            .ok_or(Failure::Sink)?;
        let rho = inputs.values.read_field(task.challenge)?;
        match task.phase {
            Phase::SliceVector => self.final_claims = Some(self.claims(inputs.values)?),
            Phase::Beta { .. } => {
                let claim = self.claim.as_mut().ok_or(Failure::Sink)?;
                claim.point = std::mem::take(&mut self.point);
                self.position
                    .take()
                    .ok_or(Failure::Sink)?
                    .finish(rho, claim);
            }
            Phase::Position { .. } => self.position.as_mut().ok_or(Failure::Sink)?.bind(rho),
            _ => {
                let message = inputs
                    .recorded
                    .rounds
                    .last()
                    .ok_or(Failure::MissingRecord)?;
                let &[lower, higher] = message.compressed.as_slice() else {
                    return Err(Failure::RoundWidth);
                };
                if matches!(task.phase, Phase::PackSegment { .. }) {
                    self.bind_pack(&[message.omitted, lower, higher], rho)?;
                } else {
                    self.opening
                        .as_mut()
                        .ok_or(Failure::Sink)?
                        .bind(rho, &[lower, message.omitted, higher]);
                }
            }
        }
        Ok(())
    }
}
