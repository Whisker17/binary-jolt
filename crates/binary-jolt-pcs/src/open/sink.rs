#[cfg(feature = "test-utils")]
use super::fault::{Opening, Point};
use super::stream::Deferred;
use super::*;
use super::{
    body::{bridge_challenges, invalid, nonce, value, values, Inputs, Kept},
    join::JoinWork,
    schedule::{Grind, Task, WindowKind},
};
use crate::backend::GrindSearch;
use crate::opening_search::{checked_nonce, GrindSite};
#[cfg(test)]
use crate::rounds::RoundState;
use binary_jolt_transcript::{
    schedule::{
        replay, replay_stream, run_host, run_host_stream, run_host_transcript,
        run_host_transcript_stream, EndState, Error, Failure, OpSink, ProducerInputs, RoundMessage,
        Values,
    },
    PreparedPow,
};
use binary_jolt_verifier::{
    transcript::BinaryJoltTranscript,
    whir::{error::WhirPhase, join::CommittedOpeningProof},
};
use std::ops::Range;

#[derive(Default)]
enum Output {
    #[default]
    None,
    Round(RoundRecord),
    Overflow,
    BodyValues,
    JoinSamples,
}

pub(super) struct Sink<'a, 'b, 's, E, O> {
    engine: HostEngine<'a, E>,
    observer: &'b mut O,
    source: Option<Source<'a>>,
    pub(super) resident_static: bool,
    pub(super) static_source: Option<Source<'a>>,
    pub(super) join: Option<JoinWork<'a, 'b>>,
    pub(super) search: Option<&'s mut dyn OpeningSearch<Error = E>>,
    #[cfg(feature = "test-utils")]
    pub(super) scope: Option<Opening>,
    body: Option<Body<'a>>,
    proofs: Vec<Body<'a>>,
    pending: Vec<Deferred>,
    output: Output,
    field: usize,
    root: Option<[u8; 32]>,
    grinds: &'b [(usize, Grind)],
    tasks: &'b [(Task, Option<usize>)],
    error: Option<PcsExecutionError<E>>,
    batch_windows: bool,
    op_base: usize,
    nonce_base: usize,
}

impl<'a, 'b, E: StdError + Send + Sync + 'static, O: FnMut(Event)> Sink<'a, 'b, '_, E, O> {
    pub(super) fn new(engine: HostEngine<'a, E>, observer: &'b mut O, source: Source<'a>) -> Self {
        Self::empty(engine, observer, Some(source))
    }

    fn empty(engine: HostEngine<'a, E>, observer: &'b mut O, source: Option<Source<'a>>) -> Self {
        Self {
            engine,
            observer,
            #[cfg(feature = "test-utils")]
            scope: source.as_ref().map(|source| bridge_scope(&source.bridge)),
            source,
            resident_static: false,
            static_source: None,
            join: None,
            search: None,
            body: None,
            proofs: Vec::new(),
            pending: Vec::new(),
            output: Output::None,
            field: 0,
            root: None,
            grinds: &[],
            tasks: &[],
            error: None,
            batch_windows: false,
            op_base: 0,
            nonce_base: 0,
        }
    }

    pub(super) fn run<T: PreparedTranscript>(
        &mut self,
        program: &'b Program,
        transcript: &mut T,
    ) -> Result<(), PcsExecutionError<E>> {
        self.execute(program, transcript, None)
    }

    pub(super) fn run_stream<T: PreparedTranscript>(
        mut self,
        program: &'b Program,
        transcript: &mut T,
        out: &mut WireOutput,
    ) -> Result<(), PcsExecutionError<E>> {
        self.execute(program, transcript, Some(out))?;
        let mut replies = self.engine.collect_gathers()?;
        for pending in self.pending {
            pending.fill(out, &mut replies)?;
        }
        if replies.iter().any(Option::is_some) {
            return Err(WhirError::JoinFormatMismatch.into());
        }
        Ok(())
    }

    fn execute<T: PreparedTranscript>(
        &mut self,
        program: &'b Program,
        transcript: &mut T,
        out: Option<&mut WireOutput>,
    ) -> Result<(), PcsExecutionError<E>> {
        self.tasks = &program.tasks;
        self.grinds = &program.grinds;
        let schedule = program.schedule()?;
        let (fields, digests, _) = schedule.slot_counts();
        let mut values = Values::with_digest_slots(
            std::iter::repeat_n(None, fields as usize),
            bounded_vec(digests as usize)?,
        );
        let batches = self.engine.batches_affine_levels();
        let host_duplex = transcript
            .device_duplex()
            .map_err(|_| WhirError::Transcript)?
            .is_some();
        let device =
            self.search.is_none() && host_duplex && (batches || self.engine.searches_grinds());
        self.batch_windows = device && batches;
        if self.batch_windows {
            return self.run_batched(
                program,
                transcript.integer_prover_transcript(),
                &mut values,
                out,
            );
        }
        let use_host_stream = if cfg!(feature = "arch") {
            self.search.is_some() || host_duplex
        } else {
            self.search.is_some() || device
        };
        let result = if use_host_stream {
            let transcript = transcript.integer_prover_transcript();
            match out {
                Some(out) => run_host_stream(&schedule, transcript, &mut values, self, out),
                None => run_host(&schedule, transcript, &mut values, self),
            }
            .map(|_| ())
        } else {
            match out {
                Some(out) => {
                    run_host_transcript_stream(&schedule, transcript, &mut values, self, out)
                }
                None => run_host_transcript(&schedule, transcript, &mut values, self),
            }
            .map(|_| ())
        };
        result.map_err(|error| self.resolve_error(error))
    }

    fn run_batched(
        &mut self,
        program: &Program,
        transcript: &mut BinaryJoltTranscript,
        values: &mut Values,
        mut out: Option<&mut WireOutput>,
    ) -> Result<(), PcsExecutionError<E>> {
        let mut start = 0;
        for window in &program.windows {
            self.run_segment(
                program,
                start..window.ops.start,
                transcript,
                values,
                out.as_deref_mut(),
            )?;
            let body = body_mut(&mut self.body)?;
            let input = body.take_batch();
            let closing = window.kind == WindowKind::Closing && body.pending_closing();
            if input.is_some() || closing {
                let schedule = program.fold_schedule(window)?;
                let start_state =
                    EndState::capture(transcript).map_err(|_| WhirError::Transcript)?;
                let run = match window.kind {
                    WindowKind::Level(FoldForm::Affine) => self.engine.run_affine_level(
                        input.ok_or_else(|| invalid(0))?,
                        &schedule,
                        &start_state,
                    )?,
                    WindowKind::Level(FoldForm::Scalar) | WindowKind::Closing => self
                        .engine
                        .run_scalar_window(input, &schedule, &start_state)?,
                };
                let (fields, _, _) = schedule.slot_counts();
                let mut batch_values =
                    Values::new(std::iter::repeat_n(None, fields as usize), Vec::new());
                let evaluate = |_: u32, inputs: ProducerInputs<'_>| {
                    run.records
                        .computed
                        .get(inputs.recorded.computed.len())
                        .copied()
                        .ok_or(Failure::MissingRecord)
                };
                let reduced = match out.as_deref_mut() {
                    Some(out) => replay_stream(
                        &schedule,
                        transcript,
                        &mut batch_values,
                        &run,
                        &[],
                        evaluate,
                        out,
                    ),
                    None => replay(
                        &schedule,
                        transcript,
                        &mut batch_values,
                        &run,
                        &[],
                        evaluate,
                    ),
                }
                .map_err(|error| {
                    tracing::debug!(failure = ?error, "WHIR device level receipt failed replay");
                    WhirError::Transcript
                })?;
                if reduced.is_some() {
                    return Err(WhirError::Transcript.into());
                }
                self.nonce_base += run.records.nonces.len();
                body.record_batch(window.kind, run.records)?;
            } else {
                self.run_segment(
                    program,
                    window.ops.clone(),
                    transcript,
                    values,
                    out.as_deref_mut(),
                )?;
            }
            start = window.ops.end;
        }
        self.run_segment(program, start..program.end(), transcript, values, out)
    }

    fn run_segment(
        &mut self,
        program: &Program,
        ops: Range<usize>,
        transcript: &mut BinaryJoltTranscript,
        values: &mut Values,
        out: Option<&mut WireOutput>,
    ) -> Result<(), PcsExecutionError<E>> {
        self.op_base = ops.start;
        let schedule = program.host_segment(ops)?;
        let run = match out {
            Some(out) => run_host_stream(&schedule, transcript, values, self, out),
            None => run_host(&schedule, transcript, values, self),
        }
        .map_err(|error| self.resolve_error(error))?;
        self.nonce_base += run.records.nonces.len();
        Ok(())
    }

    fn resolve_error(&mut self, error: Error) -> PcsExecutionError<E> {
        if let Some(error) = self.error.take() {
            return error;
        }
        if error.kind == Failure::Nonce {
            if let Some(site) = self.grind_site(error.op_index) {
                return WhirError::PhaseProofOfWork {
                    phase: site.phase,
                    level: site.level,
                    round: site.round,
                }
                .into();
            }
        }
        tracing::debug!(op_index = error.op_index, failure = ?error.kind, "WHIR schedule execution failed");
        WhirError::Transcript.into()
    }

    pub(super) fn single(mut self) -> Result<WhirOpeningProof, PcsExecutionError<E>> {
        let mut replies = self.engine.collect_gathers()?;
        let proof = self
            .proofs
            .pop()
            .ok_or_else(|| invalid(0))?
            .proof(&mut replies)?;
        if replies.iter().any(Option::is_some) {
            return Err(invalid(0).into());
        }
        Ok(proof)
    }

    pub(super) fn committed(mut self) -> Result<CommittedOpeningProof, PcsExecutionError<E>> {
        // A single wait covers both source prefixes and any joined tail.
        let mut replies = self.engine.collect_gathers()?;
        let proof = if let Some(join) = self.join.take() {
            let tail = self
                .proofs
                .pop()
                .ok_or_else(|| invalid(0))?
                .proof(&mut replies)?;
            join.proof(tail, &mut replies)?
        } else {
            let [trace, statics] = self
                .proofs
                .try_into()
                .map_err(|_| WhirError::JoinFormatMismatch)?;
            CommittedOpeningProof::TwoRecursions {
                trace: trace.proof(&mut replies)?,
                statics: statics.proof(&mut replies)?,
            }
        };
        if replies.iter().any(Option::is_some) {
            return Err(WhirError::JoinFormatMismatch.into());
        }
        Ok(proof)
    }

    fn work(&mut self, task: Task, inputs: Inputs<'_>) -> Result<(), PcsExecutionError<E>> {
        #[cfg(feature = "test-utils")]
        let _running = self.scope.map(fault::enter);
        let observer = &mut *self.observer;
        match task {
            Task::Bridge {
                draws,
                prepare_static,
            } => {
                let trace = self.source.is_some();
                let source = self
                    .source
                    .take()
                    .or_else(|| self.static_source.take())
                    .ok_or_else(|| invalid(0))?;
                #[cfg(feature = "test-utils")]
                {
                    self.scope = Some(bridge_scope(&source.bridge));
                }
                if !trace && self.resident_static {
                    self.engine.select_static(true)?;
                }
                let kept = match (&self.join, &self.static_source) {
                    (None, _) => Some(Kept::Levels),
                    (Some(join), Some(statics)) if trace => {
                        Some(join.kept(statics.context.schedule())?)
                    }
                    (Some(join), _) if self.resident_static => Some(join.static_prefix()?),
                    (Some(_), _) => None,
                };
                let body = Body::bridge(
                    source,
                    kept,
                    self.batch_windows,
                    draws,
                    inputs,
                    &mut self.engine,
                    observer,
                )?;
                if let Some(join) = self.join.as_mut().filter(|_| trace) {
                    join.resident = body.keeps_join();
                    if self.resident_static && !join.resident {
                        return Err(WhirError::JoinFormatMismatch.into());
                    }
                }
                if let (
                    true,
                    Some(draws),
                    Some(Source {
                        bridge: Bridge::Static(statics),
                        ..
                    }),
                ) = (
                    body.keeps_join(),
                    prepare_static,
                    self.static_source.as_mut(),
                ) {
                    statics.prepare(bridge_challenges(inputs, draws)?);
                }
                self.body = Some(body);
            }
            Task::Begin(index, batch) => {
                body_mut(&mut self.body)?.begin(
                    index,
                    batch,
                    inputs,
                    &mut self.engine,
                    observer,
                )?;
            }
            Task::Round => self.output = Output::Round(body_mut(&mut self.body)?.round()?),
            Task::Bind(draws, grind) => {
                body_mut(&mut self.body)?.bind(draws, grind, inputs, &mut self.engine, observer)?;
            }
            Task::FinishFolds => {
                body_mut(&mut self.body)?.finish_folds(&mut self.engine, observer)?;
            }
            Task::Encode(index) => {
                let body = body_mut(&mut self.body)?;
                body.encode(index, &mut self.engine, observer)?;
                self.root = Some(body.root()?);
            }
            Task::Overflow => self.output = Output::Overflow,
            Task::Samples(points) => {
                body_mut(&mut self.body)?.samples(
                    values(inputs, points)?,
                    &mut self.engine,
                    observer,
                )?;
                self.output = Output::BodyValues;
            }
            Task::FinalValues => {
                body_mut(&mut self.body)?.final_values()?;
                self.output = Output::BodyValues;
            }
            Task::Query(words, grind) => body_mut(&mut self.body)?.query(
                values(inputs, words)?,
                nonce(inputs, grind)?,
                &mut self.engine,
                observer,
            )?,
            Task::Entrance => {
                let mut body = self.body.take().ok_or(WhirError::JoinFormatMismatch)?;
                if let Some(numeric) = &mut body.numeric {
                    numeric.release_buffers();
                }
                let join = self.join.as_mut().ok_or(WhirError::JoinFormatMismatch)?;
                join.prefixes.push(body);
                #[cfg(feature = "test-utils")]
                {
                    self.scope = Some(Opening::Committed);
                }
            }
            Task::Closing => observer(Event::Start(Phase::LaterRounds)),
            Task::ClosingRound => {
                self.output = Output::Round(RoundRecord::Scalar(
                    body_mut(&mut self.body)?.closing_round()?,
                ));
            }
            Task::ClosingBind(draw, grind) => body_mut(&mut self.body)?.closing_bind(
                value(inputs, draw)?,
                nonce(inputs, grind)?,
                &mut self.engine,
            )?,
            Task::Complete => {
                observer(Event::End(Phase::LaterRounds));
                let body = self.body.take().ok_or_else(|| invalid(0))?;
                self.proofs.push(body);
                #[cfg(feature = "test-utils")]
                {
                    self.scope = Some(Opening::Committed);
                }
            }
            Task::BeforeGrind(Grind {
                phase,
                level,
                round,
                bits,
            }) => {
                if phase == WhirPhase::Positions {
                    if let Some(body) = &self.body {
                        if body.has_next_oracle() {
                            observer(Event::Released(ReleasePoint::NextSample(level + 1)));
                            #[cfg(feature = "test-utils")]
                            fault::at(Point::NextOracle(level))?;
                        } else {
                            #[cfg(feature = "test-utils")]
                            fault::at(Point::FinalValues)?;
                        }
                    }
                }
                #[cfg(feature = "test-utils")]
                fault::at(Point::ProofOfWork {
                    phase,
                    level,
                    round,
                })?;
                if let Some(bits) = bits {
                    if phase == WhirPhase::Positions {
                        if let Some(search) = &self.search {
                            search.validate(GrindSite {
                                phase,
                                level,
                                round,
                                bits,
                            })?;
                        }
                    }
                    observer(Event::Start(Phase::ProofOfWork));
                }
            }
            Task::AfterGrind => observer(Event::End(Phase::ProofOfWork)),
            Task::JoinEncode => {
                self.engine.select_static(false)?;
                let join = self.join.as_mut().ok_or(WhirError::JoinFormatMismatch)?;
                join.encode(&mut self.engine)?;
                self.root = Some(join.root()?);
            }
            Task::JoinSamples(points) => {
                self.join
                    .as_mut()
                    .ok_or(WhirError::JoinFormatMismatch)?
                    .sample(values(inputs, points)?, &mut self.engine)?;
                self.output = Output::JoinSamples;
            }
            Task::JoinQuery(words, grind) => self
                .join
                .as_mut()
                .ok_or(WhirError::JoinFormatMismatch)?
                .query(
                    values(inputs, words)?,
                    nonce(inputs, grind)?,
                    &mut self.engine,
                )?,
            Task::JoinTail(points, lambda, gamma, grind) => {
                self.body = Some(
                    self.join
                        .as_mut()
                        .ok_or(WhirError::JoinFormatMismatch)?
                        .tail(
                            (
                                values(inputs, points)?,
                                lambda,
                                gamma,
                                nonce(inputs, grind)?,
                            ),
                            inputs,
                            self.batch_windows,
                            &mut self.engine,
                            observer,
                        )?,
                );
            }
        }
        Ok(())
    }

    fn message(&self) -> Result<&[F128], Failure> {
        match &self.output {
            Output::Round(record) => Ok(record.values()),
            Output::Overflow => self.body.as_ref().map(Body::overflow).ok_or(Failure::Sink),
            Output::BodyValues => self.body.as_ref().map(Body::message).ok_or(Failure::Sink),
            Output::JoinSamples => self
                .join
                .as_ref()
                .map(|join| join.samples.as_slice())
                .ok_or(Failure::Sink),
            Output::None => Err(Failure::Sink),
        }
    }

    fn grind_site(&self, op_index: usize) -> Option<Grind> {
        let op_index = self.op_base.checked_add(op_index)?;
        self.grinds
            .binary_search_by_key(&op_index, |(index, _)| *index)
            .ok()
            .and_then(|index| self.grinds.get(index))
            .map(|(_, grind)| *grind)
    }
}

#[cfg(feature = "test-utils")]
fn bridge_scope(bridge: &Bridge<'_>) -> Opening {
    match bridge {
        Bridge::Trace { .. } | Bridge::Snapshot { .. } => Opening::Trace,
        Bridge::Static(_) => Opening::Static,
    }
}

impl<E: StdError + Send + Sync + 'static, O: FnMut(Event)> OpSink for Sink<'_, '_, '_, E, O> {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }

    fn computed_field(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<F128, Failure> {
        let field = self
            .message()?
            .get(self.field)
            .copied()
            .ok_or(Failure::RoundWidth)?;
        self.field += 1;
        Ok(field)
    }

    fn computed_digest(&mut self, slot: u32, _: ProducerInputs<'_>) -> Result<[u8; 32], Failure> {
        self.root.take().ok_or(Failure::UnsetDigest(slot))
    }

    fn compute(&mut self, task: u32, inputs: ProducerInputs<'_>) -> Result<(), Failure> {
        let (task, width) = *self.tasks.get(task as usize).ok_or(Failure::Sink)?;
        self.field = 0;
        self.output = Output::None;
        let inputs = Inputs {
            draws: inputs,
            nonce_base: self.nonce_base,
        };
        if let Err(error) = self.work(task, inputs) {
            self.error = Some(error);
            return Err(Failure::Sink);
        }
        if let Some(width) = width {
            if self.message()?.len() != width {
                return Err(Failure::RoundWidth);
            }
        }
        Ok(())
    }

    fn compute_stream(
        &mut self,
        task: u32,
        inputs: ProducerInputs<'_>,
        out: &mut WireOutput,
    ) -> Result<(), Failure> {
        self.compute(task, inputs)?;
        match self.tasks.get(task as usize).ok_or(Failure::Sink)?.0 {
            Task::Query(..) => {
                let witness = self
                    .body
                    .as_mut()
                    .and_then(Body::take_query)
                    .ok_or(Failure::Sink)?;
                Deferred::send(&mut self.pending, out, witness)?;
            }
            Task::JoinQuery(..) => {
                for witness in self.join.as_mut().ok_or(Failure::Sink)?.take_queries() {
                    Deferred::send(&mut self.pending, out, witness)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn grind_nonce(
        &mut self,
        op_index: usize,
        _: u32,
        pow: &PreparedPow,
    ) -> Result<Option<u64>, Failure> {
        let grind = self.grind_site(op_index).ok_or(Failure::Sink)?;
        let Some(bits) = grind.bits else {
            return Err(Failure::Difficulty);
        };
        let site = GrindSite {
            phase: grind.phase,
            level: grind.level,
            round: grind.round,
            bits,
        };
        // A caller's search answers every positions site; otherwise an opted-in
        // backend may answer or decline any site. Any declined or host-owned
        // site grinds on the host.
        let result = match self.search.as_mut() {
            Some(search) if site.phase == WhirPhase::Positions => {
                let _site = measure::grinding_site(site.phase, site.level, site.round, bits);
                search.search(site, pow).map(GrindSearch::Answered)
            }
            Some(_) => Ok(GrindSearch::Declined),
            None if self.batch_windows
                && matches!(site.phase, WhirPhase::Fold | WhirPhase::Closing) =>
            {
                Ok(GrindSearch::Declined)
            }
            None if self.engine.searches_grinds() => self.engine.search_grind(site, pow),
            None => Ok(GrindSearch::Declined),
        };
        match result {
            Ok(GrindSearch::Answered(nonce)) => checked_nonce(site, pow, nonce)
                .map(Some)
                .map_err(|_| Failure::Nonce),
            Ok(GrindSearch::Declined) => {
                #[cfg(feature = "arch")]
                if let GrindSearch::Answered(nonce) = crate::arch::pow::search(pow, bits) {
                    return checked_nonce(site, pow, nonce)
                        .map(Some)
                        .map_err(|_| Failure::Nonce);
                }
                Ok(None)
            }
            Err(error) => {
                self.error = Some(error);
                Err(Failure::Sink)
            }
        }
    }
}

fn body_mut<'s, 'a>(body: &'s mut Option<Body<'a>>) -> Result<&'s mut Body<'a>, WhirError> {
    body.as_mut().ok_or_else(|| invalid(0))
}

fn bounded_vec<T>(len: usize) -> Result<Vec<Option<T>>, WhirError> {
    let mut values = try_vec(WhirPart::Rounds, len)?;
    values.resize_with(len, || None);
    Ok(values)
}

#[cfg(test)]
#[expect(
    clippy::type_complexity,
    reason = "closing tests inspect final values, rounds and nonces"
)]
pub(super) fn test_closing(
    schedule: &Schedule,
    dense: RoundState,
    transcript: &mut impl PreparedTranscript,
) -> Result<(Vec<[F128; 2]>, Vec<Option<u32>>), WhirError> {
    TailExport::new(schedule)?.check(&dense)?;
    let mut program = Program::default();
    program.final_values(dense.message.len())?;
    program.closing(schedule)?;
    let context = OracleContext::Geometry(schedule.clone());
    let oracle = Current::Host(Oracle {
        values: OracleValues::Owned(Vec::new()),
        tree: OracleTree::Owned(MerkleTree::empty(1)?),
    });
    let mut body = Body::new(
        context,
        HashSuite::Sha3_256,
        oracle,
        opening_table(schedule)?,
    );
    body.numeric = Some(HostNumeric::new(FoldedBridge {
        message: dense.message,
        weight: dense.weight,
    })?);
    let mut observe = |_| {};
    let mut sink = Sink::empty(HostEngine::host(), &mut observe, None);
    sink.body = Some(body);
    sink.run(&program, transcript)?;
    let proof = sink.single()?;
    Ok((proof.closing_rounds, proof.closing_nonces))
}

#[cfg(test)]
#[path = "sink_tests.rs"]
mod tests;
