//! The two source prefixes and their authenticated reset into one tail.

use super::body::{invalid, positions, value, weights, Inputs, Kept, PendingEntrance};
use super::engine::QueryWitness;
#[cfg(feature = "test-utils")]
use super::fault::Opening;
use super::static_open::static_source;
use super::*;
use crate::levels::{Entrance, JoinEncode, JoinInduction, JoinTail, LevelSamples};
use crate::merkle::MerkleBuilder;
use crate::query::QueryReadback;
use crate::sample::sample_values;
use crate::static_opening::{join_source_weights, JoinSourceWeights};
use binary_jolt_transcript::schedule::Schedule as TranscriptSchedule;
use binary_jolt_verifier::{
    commitment::StaticGeometry,
    whir::{
        join::{CommittedOpeningProof, JoinProof},
        join_schedule::{JoinSchedule, Selection},
        merkle::Digest,
    },
};

pub fn open_committed<T: PreparedTranscript>(
    state: ProverState,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    transcript: &mut T,
) -> Result<CommittedOpeningProof, WhirError> {
    let selection = state
        .core
        .committed_selection(opening.geometry, statics.geometry)?;
    open_selected(
        state,
        static_state,
        opening,
        statics,
        (selection, Schedule::static_opening),
        transcript,
        &mut |_| {},
        Collect,
    )
}

/// Sends both committed sources under one bridge, with the selected joint tail.
pub fn open_committed_stream<T: PreparedTranscript>(
    state: ProverState,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), WhirError> {
    let selection = state
        .core
        .committed_selection(opening.geometry, statics.geometry)?;
    open_selected(
        state,
        static_state,
        opening,
        statics,
        (selection, Schedule::static_opening),
        transcript,
        &mut |_| {},
        out,
    )
}

/// Sends a committed opening while the trace oracle is retained by the backend.
pub fn open_committed_backend_oracle_stream<O: LevelZeroOracle, T: PreparedTranscript>(
    state: BackendProverState<O>,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), PcsExecutionError<O::Error>> {
    open_backend_oracle_selected(state, static_state, opening, statics, None, transcript, out)
}

/// Streams the committed fixture under its chosen join policy and optional grinding cap.
#[cfg(feature = "test-utils")]
pub fn open_committed_selected_stream<T: PreparedTranscript>(
    state: ProverState,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    (schedule, selection): (Option<Schedule>, Selection),
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), WhirError> {
    open_selected(
        state,
        static_state,
        opening,
        statics,
        (selection, |geometry| match schedule {
            Some(schedule) => Ok(schedule),
            None => Schedule::static_opening(geometry),
        }),
        transcript,
        &mut |_| {},
        out,
    )
}

/// Exercises either certified format without changing production selection.
#[cfg(feature = "test-utils")]
pub fn open_committed_with_selection<T: PreparedTranscript>(
    state: ProverState,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    selection: Selection,
    transcript: &mut T,
) -> Result<CommittedOpeningProof, WhirError> {
    open_selected(
        state,
        static_state,
        opening,
        statics,
        (selection, Schedule::static_opening),
        transcript,
        &mut |_| {},
        Collect,
    )
}

/// Exercises the ordinary committed opening with explicit test schedules.
#[cfg(feature = "test-utils")]
pub fn open_committed_with_schedules<T: PreparedTranscript>(
    state: ProverState,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    (static_schedule, selection): (Schedule, Selection),
    transcript: &mut T,
) -> Result<CommittedOpeningProof, WhirError> {
    open_selected(
        state,
        static_state,
        opening,
        statics,
        (selection, |_| Ok(static_schedule)),
        transcript,
        &mut |_| {},
        Collect,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "committed host inputs, selected schedule, observer and destination"
)]
fn open_selected<T: PreparedTranscript, D: Destination>(
    state: ProverState,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    schedules: (
        Selection,
        impl FnOnce(StaticGeometry) -> Result<Schedule, WhirError>,
    ),
    transcript: &mut T,
    inspect: &mut impl FnMut(&mut [F128]),
    destination: D,
) -> Result<D::Committed, WhirError> {
    let oracle = Current::Host(Oracle::level_zero(&state.core, state.codeword, state.tree)?);
    Ok(open_selected_impl(
        state.core,
        oracle,
        HostEngine::host(),
        static_state,
        opening,
        statics,
        schedules,
        transcript,
        inspect,
        destination,
    )?)
}

/// Opens both committed sources inside the retained trace oracle's scope.
pub fn open_committed_backend_oracle<O: LevelZeroOracle, T: PreparedTranscript>(
    state: BackendProverState<O>,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    transcript: &mut T,
) -> Result<CommittedOpeningProof, PcsExecutionError<O::Error>> {
    open_backend_oracle_selected(
        state,
        static_state,
        opening,
        statics,
        None,
        transcript,
        Collect,
    )
}

/// Exercises either certified format with a retained trace oracle.
#[cfg(feature = "test-utils")]
pub fn open_committed_backend_oracle_with_selection<O: LevelZeroOracle, T: PreparedTranscript>(
    state: BackendProverState<O>,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    selection: Selection,
    transcript: &mut T,
) -> Result<CommittedOpeningProof, PcsExecutionError<O::Error>> {
    open_backend_oracle_selected(
        state,
        static_state,
        opening,
        statics,
        Some(selection),
        transcript,
        Collect,
    )
}

fn open_backend_oracle_selected<O: LevelZeroOracle, T: PreparedTranscript, D: Destination>(
    state: BackendProverState<O>,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    selection: Option<Selection>,
    transcript: &mut T,
    destination: D,
) -> Result<D::Committed, PcsExecutionError<O::Error>> {
    let BackendProverState {
        core,
        oracle,
        oracle_binding,
    } = state;
    oracle.with_open(move |commands| {
        commands.check_cpu_opening()?;
        let selection = match selection {
            Some(selection) => selection,
            None => core.committed_selection(opening.geometry, statics.geometry)?,
        };
        open_selected_impl(
            core.into_trace_opening_rows(commands)?,
            Current::BackendOracle { oracle_binding },
            HostEngine::new(commands),
            static_state,
            opening,
            statics,
            (selection, Schedule::static_opening),
            transcript,
            &mut |_| {},
            destination,
        )
    })
}

/// Builds the committed opening schedule for either selection.
pub fn committed_open_schedule(
    trace: &Schedule,
    statics: &Schedule,
    image: bool,
    selection: &Selection,
) -> Result<TranscriptSchedule, WhirError> {
    Program::committed(trace, statics, image, selection)?.schedule()
}

#[expect(
    clippy::too_many_arguments,
    reason = "the committed opening binds both requests and its retained oracle scope"
)]
fn open_selected_impl<
    'a,
    D: Destination,
    T: PreparedTranscript,
    E: StdError + Send + Sync + 'static,
>(
    core: CommitCore<impl Into<OpeningRows<'a>>>,
    oracle: Current<'a>,
    mut engine: HostEngine<'a, E>,
    static_state: &'a StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    (selection, static_schedule): (
        Selection,
        impl FnOnce(StaticGeometry) -> Result<Schedule, WhirError>,
    ),
    transcript: &mut T,
    inspect: &mut impl FnMut(&mut [F128]),
    destination: D,
) -> Result<D::Committed, PcsExecutionError<E>> {
    let core = core.into_committed()?;
    let suite = core.suite;
    if static_state.shared.core.suite != suite {
        return Err(WhirError::HashSuiteMismatch {
            expected: suite,
            actual: static_state.shared.core.suite,
        }
        .into());
    }
    let trace = trace_source(core.context.clone(), core, oracle, opening)?;
    let schedule = static_schedule(statics.geometry)?;
    let is_joined = matches!(&selection, Selection::Join(_));
    let schedule = if is_joined {
        schedule
    } else {
        schedule.into_body()
    };
    super::static_open::check_static_geometry(static_state, statics)?;
    let binding = engine.prepare_static(static_state)?;
    let static_source = static_source(static_state, statics, schedule, binding.clone())?;
    let program = Program::committed(
        trace.context.schedule(),
        static_source.context.schedule(),
        statics.image.is_some(),
        &selection,
    )?;
    let mut spans = Spans::default();
    let mut observe = |event| spans.observe(event);
    let mut sink = Sink::new(engine, &mut observe, trace);
    sink.resident_static = binding.is_some();
    sink.static_source = Some(static_source);
    if let Selection::Join(schedule) = selection {
        sink.join = Some(JoinWork::new(schedule, suite, inspect, binding));
    }
    #[cfg(feature = "test-utils")]
    {
        sink.scope = Some(Opening::Committed);
    }
    destination.committed(sink, &program, transcript)
}

struct JoinedOracle {
    table: DomainTable,
    message: Vec<F128>,
    oracle: Oracle<'static>,
}

/// The joined oracle, encoded on the host or held by the backend.
enum Joined {
    Host(Box<JoinedOracle>),
    Resident(DomainTable, OracleBinding),
}

pub(super) struct JoinWork<'a, 'b> {
    static_binding: Option<OracleBinding>,
    schedule: JoinSchedule,
    suite: HashSuite,
    inspect: &'b mut dyn FnMut(&mut [F128]),
    pub(super) prefixes: Vec<Body<'a>>,
    /// Whether the backend holds the trace entrance and keeps the tail.
    pub(super) resident: bool,
    encoded: Option<Joined>,
    root: Option<Digest>,
    pub(super) samples: Vec<F128>,
    entrances: Vec<PendingEntrance>,
    position_nonce: Option<u32>,
    batch_nonce: Option<u32>,
    bridge_nonce: Option<u32>,
}

impl<'a, 'b> JoinWork<'a, 'b> {
    fn new(
        schedule: JoinSchedule,
        suite: HashSuite,
        inspect: &'b mut dyn FnMut(&mut [F128]),
        static_binding: Option<OracleBinding>,
    ) -> Self {
        Self {
            static_binding,
            schedule,
            suite,
            inspect,
            prefixes: Vec::new(),
            resident: false,
            encoded: None,
            root: None,
            samples: Vec::new(),
            entrances: Vec::new(),
            position_nonce: None,
            batch_nonce: None,
            bridge_nonce: None,
        }
    }

    /// The levels a backend that folds the trace's level 0 may keep, with
    /// the static schedule the join enters.
    pub(super) fn kept<'j>(&'j self, statics: &'j Schedule) -> Result<Kept<'j>, WhirError> {
        let entrance = |count: usize| count.checked_sub(1).ok_or(WhirError::JoinFormatMismatch);
        Ok(Kept::Join {
            entrance: entrance(self.schedule.trace_count)?,
            query_count: self.schedule.query_count,
            statics: statics
                .levels()
                .get(entrance(self.schedule.static_count)?)
                .ok_or(WhirError::JoinFormatMismatch)?,
            tail: &self.schedule.tail,
        })
    }

    pub(super) fn static_prefix(&self) -> Result<Kept<'_>, WhirError> {
        Ok(Kept::StaticEntrance {
            entrance: self
                .schedule
                .static_count
                .checked_sub(1)
                .ok_or(WhirError::JoinFormatMismatch)?,
            query_count: self.schedule.query_count,
        })
    }

    pub(super) fn encode<E>(
        &mut self,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<(), PcsExecutionError<E>> {
        let schedule = &self.schedule.tail;
        let table = opening_table(schedule)?;
        let first = schedule
            .levels()
            .first()
            .ok_or(WhirError::JoinFormatMismatch)?;
        let encoder =
            Encoder::new(&table, first.c, first.d, first.lanes()?)?.with_hash_suite(self.suite);
        if self.resident {
            let body = self
                .prefixes
                .get_mut(1)
                .ok_or(WhirError::JoinFormatMismatch)?;
            let statics = match self.static_binding.as_ref() {
                Some(binding) if body.keeps_join() => Entrance::Resident(
                    binding.clone(),
                    power(WhirPart::FinalValues, body.level()?.c)?,
                ),
                Some(_) => return Err(WhirError::JoinFormatMismatch.into()),
                None => Entrance::Host(std::mem::take(
                    &mut body
                        .numeric
                        .as_mut()
                        .ok_or(WhirError::JoinFormatMismatch)?
                        .dense
                        .message,
                )),
            };
            let request = JoinEncode::new(first, encoder, statics)?;
            let binding = request.oracle_binding().clone();
            self.root = Some(engine.encode_join(request)?);
            self.encoded = Some(Joined::Resident(table, binding));
            return Ok(());
        }
        let mut message = try_vec(WhirPart::FinalValues, encoder.message_len())?;
        message.resize(encoder.message_len(), F128::zero());
        for (slice, body) in self.prefixes.iter().enumerate() {
            let dense = &body
                .numeric
                .as_ref()
                .ok_or(WhirError::JoinFormatMismatch)?
                .dense;
            if dense
                .message
                .len()
                .checked_mul(2)
                .is_none_or(|len| len > message.len())
            {
                return Err(WhirError::JoinFormatMismatch.into());
            }
            for (z, value) in dense.message.iter().enumerate() {
                message[2 * z + slice] = *value;
            }
        }
        (self.inspect)(&mut message);
        let mut builder = MerkleBuilder::new(encoder.code_positions())?;
        let values =
            builder.fill_leaves(|leaves| encoder.encode_extension_with_leaves(&message, leaves))?;
        let tree = builder.finish(self.suite)?;
        self.root = Some(*tree.root());
        self.encoded = Some(Joined::Host(Box::new(JoinedOracle {
            table,
            message,
            oracle: Oracle {
                values: OracleValues::Owned(values),
                tree: OracleTree::Owned(tree),
            },
        })));
        Ok(())
    }

    pub(super) fn root(&self) -> Result<Digest, WhirError> {
        self.root.ok_or(WhirError::JoinFormatMismatch)
    }

    pub(super) fn sample<E>(
        &mut self,
        points: &[F128],
        engine: &mut HostEngine<'a, E>,
    ) -> Result<(), PcsExecutionError<E>> {
        self.samples = match self.encoded.as_ref() {
            Some(Joined::Host(encoded)) => sample_values(&encoded.message, points)?,
            Some(Joined::Resident(..)) if points.is_empty() => Vec::new(),
            Some(Joined::Resident(..)) => {
                let request = LevelSamples::new(0, points, self.schedule.tail.mu())?;
                engine.level_samples(request)?
            }
            None => return Err(WhirError::JoinFormatMismatch.into()),
        };
        Ok(())
    }

    pub(super) fn query<E>(
        &mut self,
        words: &[F128],
        nonce: Option<u32>,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<(), PcsExecutionError<E>> {
        self.position_nonce = nonce;
        for (index, body) in self.prefixes.iter_mut().enumerate() {
            #[cfg(feature = "test-utils")]
            let _scope = fault::enter(if index == 0 {
                Opening::Trace
            } else {
                Opening::Static
            });
            if self.static_binding.is_some() {
                engine.select_static(index == 1)?;
            }
            let positions = positions(body.level()?, words)?;
            self.entrances
                .push(body.authenticate(positions, self.schedule.query_count, engine)?);
        }
        engine.select_static(false)?;
        Ok(())
    }

    pub(super) fn tail<E>(
        &mut self,
        (points, lambda, gamma, nonce): (&[F128], u32, Option<u32>, Option<u32>),
        inputs: Inputs<'_>,
        batch_windows: bool,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<Body<'a>, PcsExecutionError<E>> {
        let [trace, mut statics] = <[Body<'_>; 2]>::try_from(std::mem::take(&mut self.prefixes))
            .map_err(|_| WhirError::JoinFormatMismatch)?;
        self.batch_nonce = nonce;
        self.bridge_nonce = trace.bridge_nonce();
        let trace_level = trace.level()?;
        let static_level = statics.level()?;
        let trace_table = DomainTable::new(trace_level.c, trace_level.d)?;
        let static_table = DomainTable::new(static_level.c, static_level.d)?;
        let schedule = &self.schedule.tail;
        let first = schedule
            .levels()
            .first()
            .ok_or(WhirError::JoinFormatMismatch)?;
        let len = power(WhirPart::FinalValues, schedule.mu())?;
        let [trace_source, mut static_source] = join_source_weights(
            len,
            [
                Encoder::new(&trace_table, trace_level.c, trace_level.d, 1)?,
                Encoder::new(&static_table, static_level.c, static_level.d, 1)?,
            ],
            [trace.entrance_positions(), statics.entrance_positions()],
            value(inputs, lambda)?,
        )?;
        let samples = weights(inputs, points, gamma, schedule.mu())?;
        let context = OracleContext::Geometry(schedule.clone());
        match self.encoded.take() {
            Some(Joined::Resident(table, binding)) => {
                let (weight, static_induction) = if let Some(binding) = self.static_binding.as_ref()
                {
                    let scale = static_source.take_scale();
                    let induced = JoinInduction::new(static_source.into_sparse()?)?.scaled(scale);
                    (
                        Entrance::Resident(
                            binding.clone(),
                            power(WhirPart::FinalValues, static_level.c)?,
                        ),
                        Some(induced),
                    )
                } else {
                    let (mut dense, _) = statics
                        .numeric
                        .take()
                        .ok_or_else(|| invalid(0))?
                        .into_parts();
                    let static_induction = if engine.induces_static_join() {
                        let _span = tracing::info_span!("whir.join_static_scale").entered();
                        Some(JoinInduction::new(
                            static_source.scale_and_split(&mut dense.weight)?,
                        )?)
                    } else {
                        let _span = tracing::info_span!("whir.join_static_induction").entered();
                        static_source.add_to(&mut dense.weight)?;
                        None
                    };
                    (Entrance::Host(dense.weight), static_induction)
                };
                let request = JoinTail::new(
                    JoinInduction::new(trace_source.into_sparse()?)?,
                    weight,
                    static_induction,
                    &samples,
                    first,
                )?;
                Body::joined(
                    (context, self.suite, table),
                    binding,
                    request,
                    batch_windows,
                    engine,
                    observer,
                )
            }
            Some(Joined::Host(encoded)) => Ok(host_tail(
                (context, self.suite),
                *encoded,
                [trace, statics],
                [trace_source, static_source],
                samples,
            )?),
            None => Err(WhirError::JoinFormatMismatch.into()),
        }
    }

    pub(super) fn take_queries(&mut self) -> impl Iterator<Item = QueryWitness> + '_ {
        self.entrances.drain(..).map(PendingEntrance::into_query)
    }

    pub(super) fn proof(
        self,
        tail: WhirOpeningProof,
        replies: &mut [Option<QueryReadback>],
    ) -> Result<CommittedOpeningProof, WhirError> {
        let root = self.root()?;
        let [trace, statics] = <[PendingEntrance; 2]>::try_from(self.entrances)
            .map_err(|_| WhirError::JoinFormatMismatch)?;
        Ok(CommittedOpeningProof::Joined(JoinProof {
            bridge_nonce: self.bridge_nonce,
            trace: trace.resolve(replies)?,
            statics: statics.resolve(replies)?,
            h_root: root,
            samples: self.samples,
            position_nonce: self.position_nonce,
            batch_nonce: self.batch_nonce,
            tail,
        }))
    }
}

/// The tail's level 0 on the host: the interleaved prefix weights with each
/// source added, plus the join samples' weights.
fn host_tail<'a>(
    (context, suite): (OracleContext, HashSuite),
    encoded: JoinedOracle,
    prefixes: [Body<'a>; 2],
    sources: [JoinSourceWeights<'_>; 2],
    samples: Vec<SampleWeight>,
) -> Result<Body<'a>, WhirError> {
    let mut weight = try_vec(WhirPart::FinalValues, encoded.message.len())?;
    weight.resize(encoded.message.len(), F128::zero());
    for (slice, (source, body)) in sources.into_iter().zip(prefixes).enumerate() {
        let (mut dense, _) = body.numeric.ok_or_else(|| invalid(0))?.into_parts();
        source.add_to(&mut dense.weight)?;
        for (z, value) in dense.weight.into_iter().enumerate() {
            weight[2 * z + slice] = value;
        }
    }
    for sample in samples {
        if sample.len() != weight.len() {
            return Err(WhirError::JoinFormatMismatch);
        }
        for (t, value) in weight.iter_mut().enumerate() {
            *value += sample.at(t);
        }
    }
    let folded = FoldedBridge {
        message: encoded.message,
        weight,
    };
    let mut body = Body::new(context, suite, Current::Host(encoded.oracle), encoded.table);
    body.numeric = Some(HostNumeric::new(folded)?);
    Ok(body)
}

#[cfg(all(test, feature = "test-utils"))]
pub(super) fn open_committed_inspected<T: PreparedTranscript>(
    state: ProverState,
    static_state: &StaticProverState,
    opening: &BitsOpening<'_>,
    statics: &StaticOpening<'_>,
    selection: Selection,
    transcript: &mut T,
    inspect: &mut impl FnMut(&mut [F128]),
) -> Result<CommittedOpeningProof, WhirError> {
    open_selected(
        state,
        static_state,
        opening,
        statics,
        (selection, Schedule::static_opening),
        transcript,
        inspect,
        Collect,
    )
}
