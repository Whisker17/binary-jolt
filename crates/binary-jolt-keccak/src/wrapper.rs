use std::{
    error::Error as StdError,
    fmt::{Display, Formatter, Result as FmtResult},
};

#[cfg(feature = "prover")]
use binary_jolt_keccak_gkr::{
    gkr_schedule_with_ticks as build_schedule, BackendError, BoundaryView, GkrSchedule, ProveError,
    ProverBackend, ProvingClaim, TranscriptPolicy, Witness,
};
use binary_jolt_keccak_gkr::{Challenger, Claims, OutputClaim, Shape, VerifierError, GKR_DOMAIN};
#[cfg(feature = "prover")]
use binary_jolt_transcript::schedule::{Failure, Op, Output, RunRecords};
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
#[cfg(feature = "test-utils")]
use jolt_transcript::PublicTrialTranscript;

#[cfg(feature = "prover")]
use crate::{nonce, schedule::difficulty};
use crate::{
    nonce::{GrindBits, ReplayNonces},
    Action, Event, EventSchedule, Phase, VerificationClaim,
};

/// Versioned integration label in the caller's existing `reduce.families` session.
pub const WRAPPER_LABEL: &[u8] = b"binary-jolt-keccak-wrapper-v1";

const LABEL_FRAME: u64 = 1;
const FIELD_FRAME: u64 = 2;

/// Admission, transcript-contract, or native reduction failure. No failure permits reuse
/// of the partially advanced transcript or acceptance of partial claims/proof bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    MessageCount {
        expected: usize,
        actual: usize,
    },
    Schedule {
        at: usize,
        expected: Option<Event>,
    },
    Binding {
        phase: Phase,
    },
    Transcript,
    MissingNonce,
    ExtraNonces,
    NonceEncoding,
    Verify(VerifierError),
    #[cfg(feature = "prover")]
    Prove(ProveError),
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "Keccak wrapper: {self:?}")
    }
}

impl StdError for Error {}

/// The caller admits the shape and binds the trace commitment before sampling the instance point.
pub struct PermutationStatement {
    shape: Shape,
    output: OutputClaim,
}

impl PermutationStatement {
    /// Admit the depth-12 reduction at the full instance point.
    pub fn new(shape: Shape, output: OutputClaim) -> Result<Self, Error> {
        if shape.depth() != 12 || output.instance.len() != shape.n_log() {
            return Err(Error::Shape);
        }
        Ok(Self { shape, output })
    }

    #[cfg(feature = "prover")]
    pub fn prove_ticked_head<'a, T, B>(
        &'a self,
        transcript: &mut T,
        schedule: &'a GkrSchedule,
        backend: &'a mut B,
    ) -> Result<ProvingClaim<'a, B>, Error>
    where
        T: FieldTranscript<F128> + ProverTranscript,
        B: ProverBackend<Error = ProveError>,
    {
        self.prove_ticked_head_stream(transcript, schedule, backend, None)
    }

    #[cfg(feature = "prover")]
    pub fn prove_ticked_head_stream<'a, T, B>(
        &'a self,
        transcript: &mut T,
        schedule: &'a GkrSchedule,
        backend: &'a mut B,
        wire: Option<&'a mut Output>,
    ) -> Result<ProvingClaim<'a, B>, Error>
    where
        T: FieldTranscript<F128> + ProverTranscript,
        B: ProverBackend<Error = ProveError>,
    {
        if backend.shape() != self.shape {
            return Err(Error::Shape);
        }
        self.bind(transcript);
        schedule
            .prove_head_stream(transcript, backend, &self.output, wire)
            .map_err(cpu_error)
    }

    fn bind<T: FieldTranscript<F128>>(&self, transcript: &mut T) {
        transcript.append(&LABEL_FRAME);
        transcript.append_bytes(WRAPPER_LABEL);
        for value in &self.output.instance {
            transcript.append(value);
        }
    }
}

/// GKR messages and little-endian u64 nonces in schedule order.
#[derive(Clone, Debug)]
pub struct Proof {
    pub messages: Vec<F128>,
    pub nonces: Vec<u8>,
}

/// Unframed wire payloads. The adapter derives every label and field frame.
pub trait StreamReader {
    /// Read a whole payload. A positive round site includes the word for the next nonce call.
    fn fields(&mut self, values: &mut [F128], round: Option<GrindBits>) -> Result<(), Error>;
    fn nonce(&mut self, bits: GrindBits) -> Result<u64, Error>;

    #[cfg(feature = "test-utils")]
    fn with_trial(
        &self,
        _run: &mut dyn FnMut(&mut dyn StreamReader) -> Result<(), Error>,
    ) -> Result<(), Error> {
        Err(Error::Shape)
    }
}

enum Input<'a> {
    Component(ReplayNonces<'a>),
    Stream(&'a mut dyn StreamReader),
}

pub struct Adapter<'a, T> {
    transcript: &'a mut T,
    statement: &'a PermutationStatement,
    events: &'a [Event],
    at: usize,
    input: Input<'a>,
    // The infallible challenger interface cannot abort. Once latched, callbacks have no
    // transcript effects before verification reports the error.
    error: Option<Error>,
}

impl<'a, T: FieldTranscript<F128>> Adapter<'a, T> {
    #[cfg(test)]
    fn new(
        transcript: &'a mut T,
        statement: &'a PermutationStatement,
        nonces: ReplayNonces<'a>,
    ) -> Result<Self, Error> {
        Self::with_ticks(transcript, statement, Input::Component(nonces), 0)
    }

    fn with_ticks(
        transcript: &'a mut T,
        statement: &'a PermutationStatement,
        input: Input<'a>,
        ticked: u32,
    ) -> Result<Self, Error> {
        let events = EventSchedule::shared(statement.shape, ticked)?.events();
        statement.bind(transcript);
        Ok(Self {
            transcript,
            statement,
            events,
            at: 0,
            input,
            error: None,
        })
    }

    pub fn transcript(&mut self) -> &mut T {
        self.transcript
    }

    fn next(&mut self, matches: impl FnOnce(Action) -> bool) -> Option<Event> {
        if self.error.is_some() {
            return None;
        }
        let expected = self.events.get(self.at).copied();
        if let Some(event) = expected.filter(|event| matches(event.action)) {
            self.at += 1;
            Some(event)
        } else {
            self.error = Some(Error::Schedule {
                at: self.at,
                expected,
            });
            None
        }
    }

    pub fn check_error(&self) -> Result<(), Error> {
        self.error.clone().map_or(Ok(()), Err)
    }

    pub fn finish(&self) -> Result<(), Error> {
        self.check_error()?;
        if self.at != self.events.len() {
            return Err(Error::Schedule {
                at: self.at,
                expected: self.events.get(self.at).copied(),
            });
        }
        match &self.input {
            Input::Component(nonces) => nonces.finish(),
            Input::Stream(_) => Ok(()),
        }
    }

    fn protect(&mut self, bits: u32) -> Result<(), Error> {
        match &mut self.input {
            Input::Component(nonces) => nonces.protect(self.transcript, bits),
            Input::Stream(reader) => {
                let difficulty = GrindBits::new(bits).ok_or(Error::NonceEncoding)?;
                let nonce = reader.nonce(difficulty)?;
                if nonce >= difficulty.nonce_bound() {
                    return Err(Error::NonceEncoding);
                }
                self.transcript
                    .check_public_grind(bits, Some(nonce))
                    .map_err(|_| Error::Transcript)
            }
        }
    }
}

impl<T: FieldTranscript<F128>> Challenger for Adapter<'_, T> {
    fn read_fields(&mut self, fields: &mut [F128]) -> Result<(), VerifierError> {
        if self.error.is_some() {
            return Err(VerifierError::Truncated);
        }
        let Input::Stream(reader) = &mut self.input else {
            return Err(VerifierError::Shape);
        };
        let round = self
            .events
            .get(self.at)
            .and_then(|event| match event.phase {
                Phase::PackSegment { .. }
                | Phase::Position { .. }
                | Phase::MiddleRound { .. }
                | Phase::InputPack { .. }
                | Phase::InputSlot { .. } => {
                    let next = self.events.get(self.at.checked_add(fields.len())?)?;
                    match next.action {
                        Action::Sample { bits, .. } if next.phase == event.phase => {
                            GrindBits::new(bits)
                        }
                        _ => None,
                    }
                }
                _ => None,
            });
        reader.fields(fields, round).map_err(|error| {
            self.error = Some(error);
            VerifierError::Truncated
        })
    }

    fn observe_label(&mut self, label: &[u8]) {
        let Some(event) = self.next(|action| action == Action::Label) else {
            return;
        };
        if label != GKR_DOMAIN {
            self.error = Some(Error::Binding { phase: event.phase });
            return;
        }
        self.transcript.append(&LABEL_FRAME);
        self.transcript.append_bytes(label);
    }

    fn observe(&mut self, value: F128) {
        let Some(event) = self.next(|action| matches!(action, Action::Observe { .. })) else {
            return;
        };
        let Action::Observe { message } = event.action else {
            return;
        };
        let expected = match event.phase {
            Phase::NativeShape => Some(F128::from_raw(if message == 0 {
                self.statement.shape.n_log()
            } else {
                12
            } as u128)),
            Phase::OutputLanes => self.statement.output.lanes.get(message).copied(),
            _ => None,
        };
        if expected.is_some_and(|expected| expected != value) {
            self.error = Some(Error::Binding { phase: event.phase });
            return;
        }
        self.transcript.append(&FIELD_FRAME);
        self.transcript.append(&value);
    }

    fn sample(&mut self) -> F128 {
        let Some(event) = self.next(|action| matches!(action, Action::Sample { .. })) else {
            return F128::zero();
        };
        let Action::Sample { bits, .. } = event.action else {
            return F128::zero();
        };
        if bits != 0 {
            if let Err(error) = self.protect(bits) {
                self.error = Some(error);
                return F128::zero();
            }
        }
        if let Ok(value) = self.transcript.challenge() {
            value
        } else {
            self.error = Some(Error::Transcript);
            F128::zero()
        }
    }

    // Every other callback advances `at` or latches an error, so the last
    // consumed event is the product sample exactly while its redraws continue.
    fn redraw(&mut self) -> F128 {
        if self.error.is_some() {
            return F128::zero();
        }
        let after_product = self
            .at
            .checked_sub(1)
            .and_then(|at| self.events.get(at))
            .is_some_and(Event::admits_redraw);
        if let Some(Ok(value)) = after_product.then(|| self.transcript.challenge()) {
            value
        } else {
            self.error = Some(Error::Transcript);
            F128::zero()
        }
    }
}

/// Replay the Keccak GKR reduction in the caller's existing transcript. Successful claims
/// still require the caller's split and commitment checks before acceptance.
pub fn verify<T: FieldTranscript<F128>>(
    transcript: &mut T,
    statement: &PermutationStatement,
    proof: &Proof,
) -> Result<Claims, Error> {
    let mut adapter = checked_adapter(transcript, statement, proof, 0)?;
    let result = binary_jolt_keccak_gkr::verify(
        &mut adapter,
        statement.shape,
        &statement.output,
        &proof.messages,
    );
    finish(adapter, result)
}

/// Consume a native reduction in place. The caller reads the split next.
pub fn verify_stream<T: FieldTranscript<F128>>(
    transcript: &mut T,
    statement: &PermutationStatement,
    reader: &mut impl StreamReader,
) -> Result<Claims, Error> {
    let (mut adapter, mut claim) = verify_head_stream(transcript, statement, reader, 0)?;
    for _ in 0..statement.shape.depth() {
        let result = claim.verify_layer(&mut adapter);
        adapter.check_error()?;
        claim = result.map_err(Error::Verify)?;
    }
    verify_tail(adapter, claim)
}

/// Read the initial native claim before any shared or standalone layers.
pub fn verify_head_stream<'a, T: FieldTranscript<F128>>(
    transcript: &'a mut T,
    statement: &'a PermutationStatement,
    reader: &'a mut impl StreamReader,
    ticked: u32,
) -> Result<(Adapter<'a, T>, VerificationClaim<'a>), Error> {
    let mut adapter = Adapter::with_ticks(transcript, statement, Input::Stream(reader), ticked)?;
    let claim = binary_jolt_keccak_gkr::verify_head_stream(
        &mut adapter,
        statement.shape,
        &statement.output,
    );
    adapter.check_error()?;
    Ok((adapter, claim.map_err(Error::Verify)?))
}

/// Begin the native reduction with a wire whose ticked layers omit their rounds.
pub fn verify_head<'a, T: FieldTranscript<F128>>(
    transcript: &'a mut T,
    statement: &'a PermutationStatement,
    proof: &'a Proof,
    ticked: u32,
) -> Result<(Adapter<'a, T>, VerificationClaim<'a>), Error> {
    let mut adapter = checked_adapter(transcript, statement, proof, ticked)?;
    let claim = binary_jolt_keccak_gkr::verify_head(
        &mut adapter,
        statement.shape,
        &statement.output,
        &proof.messages,
    );
    adapter.check_error()?;
    Ok((adapter, claim.map_err(Error::Verify)?))
}

fn checked_adapter<'a, T: FieldTranscript<F128>>(
    transcript: &'a mut T,
    statement: &'a PermutationStatement,
    proof: &'a Proof,
    ticked: u32,
) -> Result<Adapter<'a, T>, Error> {
    let expected = statement.shape.proof_len_with_ticks(ticked);
    if proof.messages.len() != expected {
        return Err(Error::MessageCount {
            expected,
            actual: proof.messages.len(),
        });
    }
    Adapter::with_ticks(
        transcript,
        statement,
        Input::Component(ReplayNonces::new(&proof.nonces)),
        ticked,
    )
}

/// Finish the openings and check that all wrapper events and nonces were used.
pub fn verify_tail<T: FieldTranscript<F128>>(
    mut adapter: Adapter<'_, T>,
    claim: VerificationClaim<'_>,
) -> Result<Claims, Error> {
    let result = claim.verify_tail(&mut adapter);
    finish(adapter, result)
}

fn finish<T: FieldTranscript<F128>>(
    adapter: Adapter<'_, T>,
    result: Result<Claims, VerifierError>,
) -> Result<Claims, Error> {
    adapter.check_error()?;
    let claims = result.map_err(Error::Verify)?;
    adapter.finish()?;
    Ok(claims)
}

#[cfg(feature = "test-utils")]
impl<T: FieldTranscript<F128> + PublicTrialTranscript> Adapter<'_, T> {
    /// Try a different saved scalar on a copy of the verifier's current transcript and cursors.
    pub fn trial_middle_opening(&mut self, claim: &VerificationClaim<'_>) -> Result<(), Error> {
        let result = self.transcript.public_trial(|transcript| {
            let mut run = |mut input: Input<'_>| {
                let input = match &mut input {
                    Input::Component(nonces) => Input::Component(nonces.clone()),
                    Input::Stream(reader) => Input::Stream(&mut **reader),
                };
                let mut trial = Adapter {
                    transcript: &mut *transcript,
                    statement: self.statement,
                    events: self.events,
                    at: self.at,
                    input,
                    error: self.error.clone(),
                };
                let changed = claim.committed() + F128::from_raw(1);
                let result = claim.verify_tail_with_committed(&mut trial, changed);
                trial
                    .check_error()
                    .and(result.map(drop).map_err(Error::Verify))
            };
            Err::<(), _>(match &self.input {
                Input::Component(nonces) => run(Input::Component(nonces.clone())),
                Input::Stream(reader) => {
                    reader.with_trial(&mut |reader| run(Input::Stream(reader)))
                }
            })
        });
        result.err().unwrap_or(Ok(()))
    }
}

/// Build the native depth-12 schedule using the wrapper's framing and grind policy.
///
/// # Errors
/// Rejects other depths or an invalid schedule layout.
#[cfg(feature = "prover")]
pub fn gkr_schedule(shape: Shape) -> Result<GkrSchedule, Error> {
    gkr_schedule_with_ticks(shape, 0)
}

#[cfg(feature = "prover")]
pub fn gkr_schedule_with_ticks(shape: Shape, ticked: u32) -> Result<GkrSchedule, Error> {
    if shape.depth() != 12 {
        return Err(Error::Shape);
    }
    build_schedule(
        shape,
        TranscriptPolicy {
            label_prefix: Some(LABEL_FRAME),
            field_prefix: Some(FIELD_FRAME),
            grind_bits: difficulty,
        },
        ticked,
    )
    .map_err(|error| Error::Prove(ProveError::Schedule(error)))
}

#[cfg(feature = "prover")]
fn proving_error(error: ProveError) -> Error {
    match error {
        ProveError::Schedule(error) if error.kind == Failure::DrawExhausted => {
            Error::Prove(ProveError::SubfieldChallenge)
        }
        ProveError::Schedule(error)
            if matches!(error.kind, Failure::Nonce | Failure::Challenge) =>
        {
            Error::Transcript
        }
        error => Error::Prove(error),
    }
}

#[cfg(feature = "prover")]
pub fn cpu_error(error: BackendError<ProveError>) -> Error {
    match error {
        BackendError::Prove(error) | BackendError::Backend(error) => proving_error(error),
    }
}

/// Serialize the native records after completing externally scheduled ticks.
#[cfg(feature = "prover")]
pub fn prove_ticked_tail<T, B>(
    transcript: &mut T,
    schedule: &GkrSchedule,
    claim: ProvingClaim<'_, B>,
) -> Result<(Proof, Claims), Error>
where
    T: FieldTranscript<F128> + ProverTranscript,
    B: ProverBackend<Error = ProveError>,
{
    let (messages, claims, records) = claim.prove_tail(transcript).map_err(cpu_error)?;
    Ok((proof(schedule, messages, records)?, claims))
}

#[cfg(feature = "prover")]
fn proof(schedule: &GkrSchedule, messages: Vec<F128>, records: RunRecords) -> Result<Proof, Error> {
    let mut nonces = Vec::new();
    let mut record = records.nonces.into_iter();
    for op in schedule.schedule().ops() {
        if let Op::Grind { bits, .. } = *op {
            let difficulty = GrindBits::new(bits).ok_or(Error::NonceEncoding)?;
            let nonce = record.next().flatten().ok_or(Error::MissingNonce)?;
            let nonce = u32::try_from(nonce).map_err(|_| Error::NonceEncoding)?;
            nonce::write(&mut nonces, difficulty, nonce).ok_or(Error::NonceEncoding)?;
        }
    }
    if record.next().is_some() {
        return Err(Error::ExtraNonces);
    }
    Ok(Proof { messages, nonces })
}

/// Prove with the caller's transcript.
/// Four subfield draws at one product site return `ProveError::SubfieldChallenge`.
#[cfg(feature = "prover")]
pub fn prove<T: FieldTranscript<F128> + ProverTranscript>(
    transcript: &mut T,
    statement: &PermutationStatement,
    witness: &Witness<impl BoundaryView>,
) -> Result<(Proof, Claims), Error> {
    if witness.shape() != statement.shape {
        return Err(Error::Shape);
    }
    let schedule = gkr_schedule(statement.shape)?;
    statement.bind(transcript);
    let (messages, claims, records) = schedule
        .prove(transcript, witness, &statement.output)
        .map_err(proving_error)?;
    Ok((proof(&schedule, messages, records)?, claims))
}

/// Proves with a native execution backend and the wrapper's transcript policy.
///
/// # Errors
/// Returns a wrapper rejection or the backend's typed execution failure.
#[cfg(feature = "prover")]
pub fn prove_with_backend<T, B>(
    transcript: &mut T,
    statement: &PermutationStatement,
    backend: &mut B,
) -> Result<(Proof, Claims), BackendError<BackendProofError<B::Error>>>
where
    T: FieldTranscript<F128> + ProverTranscript,
    B: ProverBackend,
{
    prove_with_backend_stream(transcript, statement, backend, None)
}

/// Emit each native payload at its scheduled absorb, including inline grind words.
#[cfg(feature = "prover")]
pub fn prove_with_backend_stream<T, B>(
    transcript: &mut T,
    statement: &PermutationStatement,
    backend: &mut B,
    wire: Option<&mut Output>,
) -> Result<(Proof, Claims), BackendError<BackendProofError<B::Error>>>
where
    T: FieldTranscript<F128> + ProverTranscript,
    B: ProverBackend,
{
    let wrap = |error| BackendError::Backend(BackendProofError::Wrapper(error));
    if backend.shape() != statement.shape {
        return Err(wrap(Error::Shape));
    }
    let schedule = gkr_schedule(statement.shape).map_err(wrap)?;
    statement.bind(transcript);
    let (messages, claims, records) = schedule
        .prove_with_backend_stream(transcript, backend, &statement.output, wire)
        .map_err(|error| match error {
            BackendError::Prove(error) => {
                let wrapped = proving_error(error);
                match wrapped {
                    Error::Prove(error) => BackendError::Prove(error),
                    error => wrap(error),
                }
            }
            BackendError::Backend(error) => {
                BackendError::Backend(BackendProofError::Backend(error))
            }
        })?;
    let proof = proof(&schedule, messages, records).map_err(wrap)?;
    Ok((proof, claims))
}

/// Distinguishes transcript-wrapper failures from native execution failures.
#[cfg(feature = "prover")]
#[derive(Debug)]
pub enum BackendProofError<E> {
    /// The existing transcript wrapper rejected the reduction.
    Wrapper(Error),
    /// A native kernel or transfer failed.
    Backend(E),
}

#[cfg(feature = "prover")]
impl<E: Display> Display for BackendProofError<E> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Wrapper(error) => write!(f, "{error}"),
            Self::Backend(error) => write!(f, "{error}"),
        }
    }
}

#[cfg(feature = "prover")]
impl<E: StdError + 'static> StdError for BackendProofError<E> {}

#[cfg(test)]
mod tests;
