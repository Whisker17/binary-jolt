//! Commit-time encoding, authentication and the commit samples of
//! `docs/book/src/02-commitment.md`.

use crate::backend::{
    BackendCommitCommands, CheckedCommit, CommitBackend, CommitCommands, CommitPlan, CommitRows,
    CommitSampleRequest, EncodeCommitRequest, HostOracle, OracleBinding, OwnedCommitInput,
    PcsExecutionError,
};
use crate::measure::{self, Event, Phase, Spans};
use crate::{
    merkle::{MerkleBuilder, MerkleTree},
    ntt::Encoder,
    sample::row_answers,
};
use binary_jolt_transcript::schedule::{
    run_host_field, Channel, Failure, FieldSource, Op, OpSink, ProducerInputs, RoundMessage,
    Schedule as TranscriptSchedule, ValueRange, Values,
};
#[cfg(any(test, feature = "test-utils"))]
use binary_jolt_verifier::whir::merkle::{DigestLanes, Leaves};
use binary_jolt_verifier::{
    commitment::{BitsGeometry, StaticGeometry},
    hash_suite::HashSuite,
    whir::{
        error::{WhirError, WhirPart},
        join_schedule::Selection,
        merkle::Digest,
        params::{OracleContext, ParameterSet, Schedule, TraceOpening},
        wire::WhirCommitment,
    },
};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use std::{cell::RefCell, convert::Infallible, sync::Arc, vec::IntoIter};

/// What an opening needs of its commit besides the level-zero oracle: the rows,
/// which share the caller's allocation, the commit samples and the context.
pub(crate) struct CommitCore<R> {
    pub(crate) rows: R,
    /// The suite of the commitment's Merkle tree and of every later oracle its opening builds.
    pub(crate) suite: HashSuite,
    /// The commit sample points `z_1, z_2`; empty when level zero is exact.
    pub(crate) sample_points: Vec<F128>,
    pub(crate) geometry: BitsGeometry,
    pub(crate) context: OracleContext,
}

/// Commit state consumed by one opening; rows share the caller's allocation.
pub struct ProverState<R = Arc<[[u64; 4]]>> {
    pub(crate) core: CommitCore<R>,
    pub(crate) codeword: Option<Vec<F128>>,
    pub(crate) tree: MerkleTree,
}

impl ProverState {
    /// Releases level-zero symbols. The opening reencodes the committed rows when it queries them.
    pub fn defer_codeword(&mut self) {
        self.codeword = None;
    }
}

/// Minimum level-zero codeword byte size at which host commits stream
/// tree-only without retaining the full level-zero codeword in RAM.
const STREAMING_COMMIT_MIN_CODEWORD_BYTES: usize = 16 << 20;

/// Bottom Merkle layers pruned on large deferred trees, reconstructed on demand
/// during level-zero queries from the retained rows.
const PRUNED_SKIP_LAYERS: usize = 4;

fn should_stream_commit(plan: &CommitPlan) -> bool {
    let Ok(positions) = power(WhirPart::Leaves, plan.code_log()) else {
        return false;
    };
    positions
        .checked_mul(plan.lanes())
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<F128>()))
        .is_some_and(|bytes| bytes >= STREAMING_COMMIT_MIN_CODEWORD_BYTES)
}

pub(crate) fn pruned_skip_layers(encoder: &Encoder<'_, F128>) -> usize {
    if encoder.code_positions() < (1usize << 18) || encoder.message_log() < 12 {
        return 0;
    }
    // At four million leaves a 64-leaf group still leaves at least 64K
    // roots. Smaller trees keep narrower groups for sparse openings.
    if encoder.code_positions() >= 1 << 22 {
        6
    } else {
        PRUNED_SKIP_LAYERS
    }
}

pub(crate) struct RetainedStaticOracle {
    pub(crate) core: CommitCore<Arc<Vec<[u64; 4]>>>,
    pub(crate) codeword: Option<Vec<F128>>,
    pub(crate) tree: MerkleTree,
}

/// Commit state whose level-zero codeword and tree a backend retains; consumed
/// by [`crate::open::open_backend_oracle`]. Only PCS constructs it.
pub struct BackendProverState<O> {
    pub(crate) core: CommitCore<CommitRows>,
    pub(crate) oracle: O,
    pub(crate) oracle_binding: OracleBinding,
}

impl<O> BackendProverState<O> {
    /// The opening context bound by this trace commitment: its parameter
    /// set and the selected trace schedule.
    pub fn context(&self) -> &OracleContext {
        &self.core.context
    }
}

/// The retained oracle, for conformance tests of a commit backend.
#[cfg(any(test, feature = "test-utils"))]
impl<R> ProverState<R> {
    /// Level-zero symbols currently retained by this state.
    #[cfg(feature = "test-utils")]
    pub fn codeword(&self) -> &[F128] {
        self.codeword.as_deref().unwrap_or_default()
    }

    pub fn tree(&self) -> &MerkleTree {
        &self.tree
    }

    /// Evaluates level-zero leaves and bottom-up sibling digests for
    /// `positions`, reconstructing omitted bottom layers from the retained
    /// rows when the commitment tree is pruned.
    pub fn multiproof(
        &self,
        positions: &[usize],
        level: usize,
    ) -> Result<(Leaves, Vec<DigestLanes>), WhirError>
    where
        R: AsRef<[[u64; 4]]>,
    {
        let plan = CommitPlan::new(self.core.geometry, self.core.context.clone())?
            .with_hash_suite(self.core.suite);
        crate::open::query_committed_rows(
            plan,
            self.core.rows.as_ref(),
            self.codeword.as_deref(),
            &self.tree,
            positions,
            level,
        )
    }
}

/// The retained oracle and its identity, for lifecycle tests of a backend
/// retaining the oracle that query it without an opening.
#[cfg(feature = "test-utils")]
impl<O> BackendProverState<O> {
    pub fn into_oracle(self) -> (O, OracleBinding) {
        (self.oracle, self.oracle_binding)
    }
}

/// Immutable program preprocessing shared by every static opening.
pub struct StaticProverState {
    pub(crate) geometry: StaticGeometry,
    pub(crate) shared: Arc<RetainedStaticOracle>,
}

impl StaticProverState {
    pub fn geometry(&self) -> StaticGeometry {
        self.geometry
    }
    pub fn hash_suite(&self) -> HashSuite {
        self.shared.core.suite
    }
    pub fn root(&self) -> Digest {
        *self.shared.tree.root()
    }
    pub fn rows(&self) -> &[[u64; 4]] {
        &self.shared.core.rows
    }
}

/// The transcript must bind the geometry before this call.
pub fn commit<T: FieldTranscript<F128>>(
    geometry: BitsGeometry,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), WhirError> {
    commit_with_parameters(
        geometry,
        ParameterSet::default(),
        TraceOpening::Public,
        rows,
        transcript,
    )
}

/// Commits using the selected public trace code parameters; the retained
/// state serves `opening`.
pub fn commit_with_parameters<T: FieldTranscript<F128>>(
    geometry: BitsGeometry,
    parameters: ParameterSet,
    opening: TraceOpening,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), WhirError> {
    commit_with_plan(
        CommitPlan::trace(geometry, parameters, opening)?,
        rows,
        transcript,
    )
}

/// Commits `rows` on the host under `plan`, such as a trace plan with a
/// selected hash suite ([`CommitPlan::with_hash_suite`]). Large codewords
/// stream tree-only without retaining the level-zero codeword in RAM.
pub fn commit_with_plan<T: FieldTranscript<F128>>(
    plan: CommitPlan,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), WhirError> {
    if should_stream_commit(&plan) {
        return commit_with_plan_deferred(plan, rows, transcript);
    }
    let input = OwnedCommitInput::new(plan, rows)?;
    let mut spans = Spans::default();
    commit_on_host(input, transcript, &mut |event| spans.observe(event))
}

/// Commits `rows` on the host under `plan` without retaining the level-zero
/// codeword, streaming cosets through a single reusable buffer. The opening
/// evaluates queried level-zero leaves directly from `rows`.
pub fn commit_with_plan_deferred<T: FieldTranscript<F128>>(
    plan: CommitPlan,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), WhirError> {
    commit_with_plan_deferred_skip(plan, rows, None, transcript)
}

pub(crate) fn commit_with_plan_deferred_skip<T: FieldTranscript<F128>>(
    plan: CommitPlan,
    rows: &Arc<[[u64; 4]]>,
    skip_override: Option<usize>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), WhirError> {
    plan.check_rows(rows.len())?;
    let domain = plan.domain()?;
    let encoder = plan.encoder(&domain)?;
    let skip_layers = skip_override.unwrap_or_else(|| pruned_skip_layers(&encoder));
    let mut spans = Spans::default();
    let mut observer = |event| spans.observe(event);
    let (commitment, core, tree) = finish(
        &plan,
        Arc::clone(rows),
        transcript,
        &mut observer,
        &mut (),
        |(), rows| {
            let mut encode_spans = Spans::default();
            let tree = encode_tree_only_on_host(&encoder, rows, skip_layers, &mut |event| {
                encode_spans.observe(event);
            })?;
            Ok((*tree.root(), tree))
        },
        |(), rows, points| row_answers(rows, points),
    )?;
    Ok((
        commitment,
        ProverState {
            core,
            codeword: None,
            tree,
        },
    ))
}

/// Commits the trace rows through `backend` for a public opening;
/// PCS validates the request before the backend sees it and owns result
/// assembly and transcript order.
pub fn commit_with_backend<B: CommitBackend, T: FieldTranscript<F128>>(
    backend: &mut B,
    geometry: BitsGeometry,
    parameters: ParameterSet,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), PcsExecutionError<B::Error>> {
    let input = OwnedCommitInput::trace(geometry, parameters, TraceOpening::Public, rows)?;
    commit_with_input(backend, input, transcript)
}

/// [`commit_with_backend`] of an input its caller already checked, by
/// [`OwnedCommitInput::trace`].
pub fn commit_with_input<B: CommitBackend, T: FieldTranscript<F128>>(
    backend: &mut B,
    input: OwnedCommitInput,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), PcsExecutionError<B::Error>> {
    commit_host_through(backend, input, transcript, &RefCell::new(|_| {}))
}

/// [`commit_with_backend`] for a backend that keeps the level-zero codeword and
/// tree: only the root returns, and the opening queries the retained oracle.
#[expect(
    clippy::type_complexity,
    reason = "the commitment and the state holding the backend's oracle"
)]
pub fn commit_backend_oracle_with_backend<B, T>(
    backend: &mut B,
    geometry: BitsGeometry,
    parameters: ParameterSet,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<
    (
        WhirCommitment,
        BackendProverState<<B::Commands as BackendCommitCommands>::Oracle>,
    ),
    PcsExecutionError<B::Error>,
>
where
    B: CommitBackend,
    B::Commands: BackendCommitCommands,
    T: FieldTranscript<F128>,
{
    let input = OwnedCommitInput::trace(geometry, parameters, TraceOpening::Public, rows)?;
    commit_backend_oracle_with_input(backend, input, transcript)
}

/// [`commit_backend_oracle_with_backend`] of an input its caller already checked, by
/// [`OwnedCommitInput::trace`].
#[expect(
    clippy::type_complexity,
    reason = "the commitment and the state holding the backend's oracle"
)]
pub fn commit_backend_oracle_with_input<B, T>(
    backend: &mut B,
    input: OwnedCommitInput,
    transcript: &mut T,
) -> Result<
    (
        WhirCommitment,
        BackendProverState<<B::Commands as BackendCommitCommands>::Oracle>,
    ),
    PcsExecutionError<B::Error>,
>
where
    B: CommitBackend,
    B::Commands: BackendCommitCommands,
    T: FieldTranscript<F128>,
{
    let (commitment, core, (oracle, oracle_binding)) = commit_through(
        backend,
        input,
        transcript,
        &RefCell::new(|_| {}),
        |commands, request, checked| {
            Ok(commands
                .encode_commit_backend_oracle(request)?
                .checked(checked)?)
        },
    )?;
    Ok((
        commitment,
        BackendProverState {
            core,
            oracle,
            oracle_binding,
        },
    ))
}

/// Commits the static rows with the trace packing and encoder at the static
/// level-zero parameters. The caller must first bind the static transcript metadata.
/// The shared immutable state is retained for the per-proof openings.
pub fn commit_static<T: FieldTranscript<F128>>(
    geometry: StaticGeometry,
    rows: &Arc<Vec<[u64; 4]>>,
    transcript: &mut T,
) -> Result<(WhirCommitment, StaticProverState), WhirError> {
    commit_static_with_suite(HashSuite::default(), geometry, rows, transcript)
}

/// [`commit_static`] with its trees hashed under `suite`.
pub fn commit_static_with_suite<T: FieldTranscript<F128>>(
    suite: HashSuite,
    geometry: StaticGeometry,
    rows: &Arc<Vec<[u64; 4]>>,
    transcript: &mut T,
) -> Result<(WhirCommitment, StaticProverState), WhirError> {
    let plan = CommitPlan::new(
        geometry.table(),
        OracleContext::Geometry(Schedule::static_table(geometry)?),
    )?
    .with_hash_suite(suite);
    plan.check_rows(rows.len())?;
    let stream = should_stream_commit(&plan);
    let (key, core, (codeword, tree)) = finish(
        &plan,
        Arc::clone(rows),
        transcript,
        &mut |_| {},
        &mut (),
        |(), rows| {
            let domain = plan.domain()?;
            let encoder = plan.encoder(&domain)?;
            if stream {
                let skip = pruned_skip_layers(&encoder);
                let tree = encode_tree_only_on_host(&encoder, rows, skip, &mut |_| {})?;
                Ok((*tree.root(), (None, tree)))
            } else {
                let (codeword, tree) = encode_on_host(&encoder, rows, &mut |_| {})?;
                Ok((*tree.root(), (Some(codeword), tree)))
            }
        },
        |(), rows, points| row_answers(rows, points),
    )?;
    Ok((
        key,
        StaticProverState {
            geometry,
            shared: Arc::new(RetainedStaticOracle {
                core,
                codeword,
                tree,
            }),
        },
    ))
}

/// Explicit test schedule with at most 32 initial lanes; no soundness claim is
/// made for its parameters.
#[cfg(any(test, feature = "test-utils"))]
pub fn commit_with_schedule<T: FieldTranscript<F128>>(
    geometry: BitsGeometry,
    schedule: Schedule,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), WhirError> {
    let input = OwnedCommitInput::new(
        CommitPlan::new(geometry, OracleContext::Geometry(schedule))?,
        rows,
    )?;
    let mut spans = Spans::default();
    commit_on_host(input, transcript, &mut |event| spans.observe(event))
}

/// [`commit_with_backend`] for an explicit test schedule, which carries no
/// trace parameter set.
#[cfg(any(test, feature = "test-utils"))]
pub fn commit_with_backend_schedule<B: CommitBackend, T: FieldTranscript<F128>>(
    backend: &mut B,
    geometry: BitsGeometry,
    schedule: Schedule,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), PcsExecutionError<B::Error>> {
    let input = OwnedCommitInput::new(CommitPlan::with_schedule(geometry, schedule)?, rows)?;
    commit_host_through(backend, input, transcript, &RefCell::new(|_| {}))
}

fn commit_on_host<T: FieldTranscript<F128>>(
    input: OwnedCommitInput,
    transcript: &mut T,
    observer: &mut impl FnMut(Event),
) -> Result<(WhirCommitment, ProverState), WhirError> {
    let observer = RefCell::new(observer);
    Ok(commit_host_through(
        &mut HostBackend {
            observer: &observer,
        },
        input,
        transcript,
        &observer,
    )?)
}

fn commit_host_through<B: CommitBackend, T: FieldTranscript<F128>, O: FnMut(Event)>(
    backend: &mut B,
    input: OwnedCommitInput,
    transcript: &mut T,
    observer: &RefCell<O>,
) -> Result<(WhirCommitment, ProverState), PcsExecutionError<B::Error>> {
    let (commitment, core, (codeword, tree)) = commit_through(
        backend,
        input,
        transcript,
        observer,
        |commands, request, checked| {
            let (codeword, tree) = commands.encode_commit(request)?.checked(checked)?;
            Ok((*tree.root(), (codeword, tree)))
        },
    )?;
    Ok((
        commitment,
        ProverState {
            core: core.into_host()?,
            codeword: Some(codeword),
            tree,
        },
    ))
}

type Assembled<R, H> = (WhirCommitment, CommitCore<R>, H);

/// Issues the one encode request inside the backend's scope; `encode` returns
/// the root and whatever holds the oracle, checked against the input, before
/// the root is absorbed.
fn commit_through<B, T, O, H>(
    backend: &mut B,
    input: OwnedCommitInput,
    transcript: &mut T,
    observer: &RefCell<O>,
    encode: impl FnOnce(
        &mut B::Commands,
        EncodeCommitRequest,
        &CheckedCommit,
    ) -> Result<(Digest, H), PcsExecutionError<B::Error>>,
) -> Result<Assembled<CommitRows, H>, PcsExecutionError<B::Error>>
where
    B: CommitBackend,
    T: FieldTranscript<F128>,
    O: FnMut(Event),
{
    backend.with_commit(input, |commands, input| {
        let (request, checked) = input.issue();
        finish(
            &checked.plan,
            checked.rows.clone(),
            transcript,
            &mut |event| observer.borrow_mut()(event),
            commands,
            |commands, _| encode(commands, request, &checked),
            |commands, rows, points| match rows {
                CommitRows::Host(rows) => Ok(row_answers(rows, points)?),
                CommitRows::BackendOracle { rows, .. } => commands.commit_samples(
                    CommitSampleRequest::new(checked.oracle.clone(), points, *rows)?,
                ),
            },
        )
    })
}

/// The CPU backend: the existing encoder and Merkle builder.
struct HostBackend<'a, O> {
    observer: &'a RefCell<O>,
}

impl<O: FnMut(Event)> CommitBackend for HostBackend<'_, O> {
    type Error = Infallible;
    type Commands = Self;

    fn with_commit<R>(
        &mut self,
        input: OwnedCommitInput,
        finish: impl FnOnce(&mut Self, OwnedCommitInput) -> Result<R, PcsExecutionError<Infallible>>,
    ) -> Result<R, PcsExecutionError<Infallible>> {
        finish(self, input)
    }
}

impl<O: FnMut(Event)> CommitCommands for HostBackend<'_, O> {
    type Error = Infallible;

    fn encode_commit(
        &mut self,
        request: EncodeCommitRequest,
    ) -> Result<HostOracle, PcsExecutionError<Infallible>> {
        let (codeword, tree) = encode_on_host(
            &request.encoder()?,
            request.rows()?,
            &mut *self.observer.borrow_mut(),
        )?;
        Ok(HostOracle::new(codeword, tree.into_nodes()))
    }
}

fn encode_on_host(
    encoder: &Encoder<'_, F128>,
    rows: &[[u64; 4]],
    observer: &mut impl FnMut(Event),
) -> Result<(Vec<F128>, MerkleTree), WhirError> {
    let (codeword, builder) = measure::run(observer, Phase::LevelZeroEncode, || {
        let mut builder = MerkleBuilder::new(encoder.code_positions())?;
        let codeword = encoder.encode_rows_with_tree(rows, &mut builder)?;
        Ok::<_, WhirError>((codeword, builder))
    })?;
    let tree = measure::run(observer, Phase::LevelZeroTree, || {
        builder.finish(encoder.hash_suite())
    })?;
    Ok((codeword, tree))
}

fn encode_tree_only_on_host(
    encoder: &Encoder<'_, F128>,
    rows: &[[u64; 4]],
    skip_layers: usize,
    observer: &mut impl FnMut(Event),
) -> Result<MerkleTree, WhirError> {
    let builder = measure::run(observer, Phase::LevelZeroEncode, || {
        let mut builder = MerkleBuilder::new_pruned(encoder.code_positions(), skip_layers)?;
        encoder.encode_rows_tree_only(rows, &mut builder)?;
        Ok::<_, WhirError>(builder)
    })?;
    measure::run(observer, Phase::LevelZeroTree, || {
        builder.finish(encoder.hash_suite())
    })
}

impl<R> CommitCore<R> {
    /// The same commitment, opened in committed mode on the source
    /// its selection fixes. Only a commitment made for that opening
    /// ([`TraceOpening::Committed`]) qualifies, and it carries exactly the
    /// commit samples of that schedule's level 0.
    pub(crate) fn into_committed(self) -> Result<Self, WhirError> {
        if let OracleContext::Trace(context) = &self.context {
            context.check_committed(self.geometry)?;
        }
        let expected = self.context.schedule().commit_samples();
        if self.sample_points.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::CommitSamples,
                expected,
                actual: self.sample_points.len(),
            });
        }
        Ok(self)
    }

    /// The committed selection this commitment opens at the claimed
    /// `geometry` beside a `static_geometry` table ([`Selection::committed`]);
    /// at the commitment's geometry its trace schedule is this commitment's
    /// schedule, and the opening rejects any other geometry.
    pub(crate) fn committed_selection(
        &self,
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
    ) -> Result<Selection, WhirError> {
        Selection::committed(self.context.committed(geometry, static_geometry)?)
            .map(|(selection, _)| selection)
    }
}

impl CommitCore<CommitRows> {
    pub(crate) fn into_host(self) -> Result<CommitCore<Arc<[[u64; 4]]>>, WhirError> {
        Ok(CommitCore {
            rows: Arc::clone(self.rows.host()?),
            suite: self.suite,
            sample_points: self.sample_points,
            geometry: self.geometry,
            context: self.context,
        })
    }
}

/// Builds the commit's transcript schedule for the given number of OOD samples.
pub fn commit_schedule(commit_samples: usize) -> Result<TranscriptSchedule, WhirError> {
    let count = u32::try_from(commit_samples).map_err(|_| WhirError::LengthOverflow {
        part: WhirPart::CommitSamples,
    })?;
    let mut builder = TranscriptSchedule::builder(count, 1, 0);
    let mut push = |op| builder.push(op).map_err(|_| WhirError::Transcript);
    push(Op::AbsorbDigest { digest: 0 })?;
    if count != 0 {
        let samples = ValueRange {
            start: 0,
            len: count,
        };
        push(Op::Compute { task: 0 })?;
        push(Op::Squeeze { into: samples })?;
        push(Op::Absorb {
            channel: Channel::Public,
            values: samples,
            source: FieldSource::Computed,
        })?;
    }
    builder.build(None).map_err(|_| WhirError::Transcript)
}

struct CommitProducer<'a, C, R, H, E, D, F, O> {
    commands: &'a mut C,
    rows: &'a R,
    observer: &'a mut O,
    encode: Option<D>,
    evaluate: Option<F>,
    samples: IntoIter<F128>,
    oracle: Option<H>,
    error: Option<E>,
}

impl<C, R, H, E, D, F, O> OpSink for CommitProducer<'_, C, R, H, E, D, F, O>
where
    E: From<WhirError>,
    D: FnOnce(&mut C, &R) -> Result<(Digest, H), E>,
    F: FnOnce(&mut C, &R, &[F128]) -> Result<Vec<F128>, E>,
    O: FnMut(Event),
{
    fn computed_digest(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<Digest, Failure> {
        let encode = self.encode.take().ok_or(Failure::Sink)?;
        let (root, oracle) = encode(self.commands, self.rows).map_err(|error| {
            self.error = Some(error);
            Failure::Sink
        })?;
        self.oracle = Some(oracle);
        Ok(root)
    }

    fn compute(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<(), Failure> {
        (self.observer)(Event::Start(Phase::CommitSample));
        Ok(())
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        if let Some(evaluate) = self.evaluate.take() {
            let points = inputs.recorded.squeezed;
            let samples = evaluate(self.commands, self.rows, points).map_err(|error| {
                self.error = Some(error);
                Failure::Sink
            })?;
            if samples.len() != points.len() {
                self.error = Some(
                    WhirError::Shape {
                        part: WhirPart::CommitSamples,
                        expected: points.len(),
                        actual: samples.len(),
                    }
                    .into(),
                );
                return Err(Failure::Sink);
            }
            self.samples = samples.into_iter();
        }
        self.samples.next().ok_or(Failure::UnsetValue)
    }

    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }
}

fn finish<T: FieldTranscript<F128>, C, R, H, E: From<WhirError>>(
    plan: &CommitPlan,
    rows: R,
    transcript: &mut T,
    observer: &mut impl FnMut(Event),
    commands: &mut C,
    encode: impl FnOnce(&mut C, &R) -> Result<(Digest, H), E>,
    evaluate: impl FnOnce(&mut C, &R, &[F128]) -> Result<Vec<F128>, E>,
) -> Result<Assembled<R, H>, E> {
    let context = plan.context();
    let schedule = commit_schedule(plan.commit_samples())?;
    let mut values =
        Values::with_digest_slots((0..schedule.slot_counts().0).map(|_| None), vec![None]);
    let mut producer = CommitProducer {
        commands,
        rows: &rows,
        observer,
        encode: Some(encode),
        evaluate: Some(evaluate),
        samples: IntoIter::default(),
        oracle: None,
        error: None,
    };
    let (records, _) =
        run_host_field(&schedule, transcript, &mut values, &mut producer).map_err(|_| {
            producer
                .error
                .take()
                .unwrap_or_else(|| WhirError::Transcript.into())
        })?;
    let oracle = producer.oracle.ok_or(WhirError::Transcript)?;
    let root = values.read_digest(0).map_err(|_| WhirError::Transcript)?;
    if plan.commit_samples() != 0 {
        observer(Event::End(Phase::CommitSample));
    }
    Ok((
        WhirCommitment {
            parameters: context.parameters(),
            root,
            samples: records.computed,
        },
        CommitCore {
            rows,
            suite: plan.hash_suite(),
            sample_points: records.squeezed,
            geometry: plan.geometry(),
            context: context.clone(),
        },
        oracle,
    ))
}

pub(crate) fn power(part: WhirPart, exponent: usize) -> Result<usize, WhirError> {
    let exponent = u32::try_from(exponent).map_err(|_| WhirError::LengthOverflow { part })?;
    1usize
        .checked_shl(exponent)
        .ok_or(WhirError::LengthOverflow { part })
}

/// Snapshot commitment at its size-only rate-1/2 geometry, on its own session.
pub(crate) fn commit_snapshot<T: FieldTranscript<F128>>(
    geometry: BitsGeometry,
    rows: &Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(WhirCommitment, ProverState), WhirError> {
    let plan = CommitPlan::snapshot(geometry)?;
    if should_stream_commit(&plan) {
        return commit_with_plan_deferred(plan, rows, transcript);
    }
    let input = OwnedCommitInput::new(plan, rows)?;
    let mut spans = Spans::default();
    commit_on_host(input, transcript, &mut |event| spans.observe(event))
}

#[cfg(test)]
#[path = "commit_tests.rs"]
mod tests;
