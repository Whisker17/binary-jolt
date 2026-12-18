//! Opening orchestration: bridge, lane rounds, authenticated oracles and closing.

use crate::{
    backend::{
        CommitPlan, CommitRows, LevelZeroOracle, LevelZeroQueries, OracleBinding, PcsExecutionError,
    },
    bridge::{BridgeTables, FirstRound, FoldedBridge},
    commit::{power, BackendProverState, CommitCore, ProverState, StaticProverState},
    induce::{ClaimWeights, InductionPlan},
    measure::{self, Event, Phase, ReleasePoint, Spans},
    merkle::MerkleTree,
    ntt::Encoder,
    opening_search::OpeningSearch,
    query::{LevelZeroQueryCapacity, QueryPlan},
    sample::SampleWeight,
};
use binary_jolt_transcript::schedule::Schedule as TranscriptSchedule;
use binary_jolt_verifier::{
    commitment::{BitsGeometry, BitsOpening, Face, FaceClaim, StaticOpening},
    hash_suite::HashSuite,
    transcript::PreparedTranscript,
    whir::{
        bridge::slice_claims,
        code::DomainTable,
        error::{checked_product, try_vec, WhirError, WhirPart},
        fold::{FoldForm, RoundRecord},
        merkle::{DigestLanes, Leaves},
        params::{Level, OracleContext, Schedule},
        wire::{StaticOpeningProof, WhirLevelMessage, WhirLevelProof, WhirOpeningProof},
    },
};
use jolt_field::{CanonicalBytes, Zero, F128};
use std::{error::Error as StdError, sync::Arc};

mod body;
mod closing;
mod engine;
mod numeric;
mod schedule;
mod sink;
mod stream;

use binary_jolt_transcript::schedule::Output as WireOutput;
use stream::{Collect, Destination};

use body::{Body, Bridge, OpeningRows, Source};
use closing::TailExport;
use engine::{Current, HostEngine, QueriedOracle};
use numeric::{zero_fold_bridge, HostNumeric, LevelFold};
use schedule::Program;
use sink::Sink;

#[cfg(test)]
use sink::test_closing;

#[cfg(feature = "test-utils")]
pub use crate::rounds::{affine_level, AffineFolds, AffineResponse};

/// Builds the common host and retained-oracle opening schedule.
pub fn open_schedule(schedule: &Schedule) -> Result<TranscriptSchedule, WhirError> {
    Program::trace(schedule)?.schedule()
}

/// Consumes the commit state after the caller has bound the complete request.
pub fn open<T: PreparedTranscript>(
    state: ProverState,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
) -> Result<WhirOpeningProof, WhirError> {
    let context = state.core.context.clone();
    let mut spans = Spans::default();
    open_host(
        context,
        state,
        opening,
        transcript,
        &mut |event| {
            spans.observe(event);
        },
        Collect,
    )
}

/// Opens inside the retained level-zero oracle's scope.
pub fn open_backend_oracle<O: LevelZeroOracle, T: PreparedTranscript>(
    state: BackendProverState<O>,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
) -> Result<WhirOpeningProof, PcsExecutionError<O::Error>> {
    open_backend(state, opening, transcript, Collect)
}

/// Sends an ordinary opening on the caller's transcript and output.
pub fn open_stream<T: PreparedTranscript>(
    state: ProverState,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), WhirError> {
    let context = state.core.context.clone();
    let mut spans = Spans::default();
    open_host(
        context,
        state,
        opening,
        transcript,
        &mut |event| spans.observe(event),
        out,
    )
}

/// Sends an ordinary opening while the oracle is retained by the backend.
pub fn open_backend_oracle_stream<O: LevelZeroOracle, T: PreparedTranscript>(
    state: BackendProverState<O>,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), PcsExecutionError<O::Error>> {
    open_backend(state, opening, transcript, out)
}

fn open_backend<O: LevelZeroOracle, T: PreparedTranscript, D: Destination>(
    state: BackendProverState<O>,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
    destination: D,
) -> Result<D::Single, PcsExecutionError<O::Error>> {
    let BackendProverState {
        core,
        oracle,
        oracle_binding,
    } = state;
    oracle.with_open(move |commands| {
        commands.check_cpu_opening()?;
        let mut spans = Spans::default();
        open_impl(
            core.context.clone(),
            core.into_trace_opening_rows(commands)?,
            HostEngine::new(commands),
            Current::BackendOracle { oracle_binding },
            opening,
            transcript,
            None,
            &mut |event| spans.observe(event),
            destination,
        )
    })
}

impl CommitCore<CommitRows> {
    fn into_trace_opening_rows<'a, Q: LevelZeroQueries>(
        self,
        commands: &mut Q,
    ) -> Result<CommitCore<OpeningRows<'a>>, PcsExecutionError<Q::Error>> {
        let folds = if scalar_level_zero(self.context.schedule()) {
            commands.folds_level_zero_scalar()
        } else {
            commands.folds_level_zero()
        };
        self.into_opening_rows(commands, folds)
    }

    /// Keeps the rows on a backend that supports the opening's bridge and fold form.
    fn into_opening_rows<'a, Q: LevelZeroQueries>(
        self,
        commands: &mut Q,
        folds: bool,
    ) -> Result<CommitCore<OpeningRows<'a>>, PcsExecutionError<Q::Error>> {
        let folds = folds
            && (!scalar_level_zero(self.context.schedule()) || commands.folds_level_zero_scalar());
        let rows = match self.rows {
            CommitRows::Host(rows) => OpeningRows::Shared(rows),
            CommitRows::BackendOracle { rows, .. } if folds => OpeningRows::Backend(rows),
            CommitRows::BackendOracle { rows: expected, .. } => {
                let rows = commands.read_opening_rows(expected)?;
                if rows.len() != expected {
                    return Err(WhirError::Shape {
                        part: WhirPart::Rows,
                        expected,
                        actual: rows.len(),
                    }
                    .into());
                }
                OpeningRows::Readback(rows)
            }
        };
        Ok(CommitCore {
            rows,
            suite: self.suite,
            sample_points: self.sample_points,
            geometry: self.geometry,
            context: self.context,
        })
    }
}

/// Use the same explicit test schedule supplied at commit.
#[cfg(any(test, feature = "test-utils"))]
pub fn open_with_schedule<T: PreparedTranscript>(
    schedule: Schedule,
    state: ProverState,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
) -> Result<WhirOpeningProof, WhirError> {
    let mut spans = Spans::default();
    open_host(
        OracleContext::Geometry(schedule),
        state,
        opening,
        transcript,
        &mut |event| spans.observe(event),
        Collect,
    )
}

fn open_host<T: PreparedTranscript, D: Destination>(
    context: OracleContext,
    state: ProverState,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
    observer: &mut impl FnMut(Event),
    destination: D,
) -> Result<D::Single, WhirError> {
    let ProverState {
        core,
        codeword,
        tree,
    } = state;
    let oracle = Current::Host(Oracle::level_zero(&core, codeword, tree)?);
    Ok(open_impl(
        context,
        core,
        HostEngine::host(),
        oracle,
        opening,
        transcript,
        None,
        observer,
        destination,
    )?)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the shared trace route binds one oracle and optional nonce search"
)]
fn open_impl<'a, D: Destination, T: PreparedTranscript, E: StdError + Send + Sync + 'static>(
    context: OracleContext,
    core: CommitCore<impl Into<OpeningRows<'a>>>,
    engine: HostEngine<'a, E>,
    oracle: Current<'a>,
    opening: &BitsOpening<'_>,
    transcript: &mut T,
    search: Option<&mut dyn OpeningSearch<Error = E>>,
    observer: &mut impl FnMut(Event),
    destination: D,
) -> Result<D::Single, PcsExecutionError<E>> {
    let source = trace_source(context, core, oracle, opening)?;
    let program = Program::trace(source.context.schedule())?;
    let mut sink = Sink::new(engine, observer, source);
    sink.search = search;
    destination.single(sink, &program, transcript)
}

fn trace_source<'a>(
    context: OracleContext,
    core: CommitCore<impl Into<OpeningRows<'a>>>,
    oracle: Current<'a>,
    opening: &BitsOpening<'_>,
) -> Result<Source<'a>, WhirError> {
    let point = trace_point(core.geometry, opening)?;
    let schedule = context.schedule();
    let _ = schedule.validate_geometry(core.geometry)?;
    if core.sample_points.len() != schedule.commit_samples() {
        return Err(WhirError::Shape {
            part: WhirPart::CommitSamples,
            expected: schedule.commit_samples(),
            actual: core.sample_points.len(),
        });
    }
    Ok(Source {
        context,
        suite: core.suite,
        oracle,
        bridge: Bridge::Trace {
            rows: core.rows.into(),
            point,
            samples: core.sample_points,
        },
    })
}

fn trace_point(geometry: BitsGeometry, opening: &BitsOpening<'_>) -> Result<Vec<F128>, WhirError> {
    if geometry != opening.geometry {
        return Err(WhirError::GeometryMismatch {
            expected: geometry,
            actual: opening.geometry,
        });
    }
    let _ = slice_claims(
        &FaceClaim {
            row_point: opening.row_point,
            column_point: opening.column_point,
            columns: opening.columns,
        },
        opening.geometry,
    )?;
    let mut point = Vec::new();
    point.extend(opening.column_point.last().copied());
    point.extend_from_slice(opening.row_point);
    Ok(point)
}

fn scalar_level_zero(schedule: &Schedule) -> bool {
    schedule
        .levels()
        .first()
        .is_some_and(|level| level.k == 0 || level.kind.fold_form() == FoldForm::Scalar)
}

fn opening_table(schedule: &Schedule) -> Result<DomainTable, WhirError> {
    let first = schedule.levels().first().ok_or(WhirError::Shape {
        part: WhirPart::Levels,
        expected: 1,
        actual: 0,
    })?;
    let table = DomainTable::new(first.c, first.d)?;
    for level in schedule.levels() {
        table.validate_dimensions(level.c, level.d)?;
    }
    Ok(table)
}

enum OracleValues<'a> {
    Owned(Vec<F128>),
    Shared(&'a [F128]),
    Deferred(DeferredRows<'a>),
}

enum OracleTree<'a> {
    Owned(MerkleTree),
    Shared(&'a MerkleTree),
}
impl OracleTree<'_> {
    fn as_ref(&self) -> &MerkleTree {
        match self {
            Self::Owned(tree) => tree,
            Self::Shared(tree) => tree,
        }
    }
}
struct Oracle<'a> {
    values: OracleValues<'a>,
    tree: OracleTree<'a>,
}

mod deferred;
use deferred::DeferredRows;

impl Oracle<'_> {
    fn level_zero(
        core: &CommitCore<Arc<[[u64; 4]]>>,
        codeword: Option<Vec<F128>>,
        tree: MerkleTree,
    ) -> Result<Self, WhirError> {
        let values = match codeword {
            Some(values) => OracleValues::Owned(values),
            None => OracleValues::Deferred(DeferredRows::new(
                Arc::clone(&core.rows),
                CommitPlan::new(core.geometry, core.context.clone())?.with_hash_suite(core.suite),
            )),
        };
        Ok(Self {
            values,
            tree: OracleTree::Owned(tree),
        })
    }

    /// Evaluates opened leaves and their authentication digests, handling both
    /// full and bottom-pruned Merkle trees.
    fn query(
        &self,
        suite: HashSuite,
        plan: &QueryPlan,
    ) -> Result<(Leaves, Vec<DigestLanes>), WhirError> {
        let tree = self.tree.as_ref();
        if let OracleValues::Deferred(rows) = &self.values {
            let _site = measure::site("leaf_gather", plan.level_index(), None);
            return rows.leaves_and_digests(plan, tree);
        }
        let leaves = {
            let _site = measure::site("leaf_gather", plan.level_index(), None);
            self.leaves(plan)?
        };
        let digests = {
            let _site = measure::site("sibling_gather", plan.level_index(), None);
            let skip = tree.skip_layers();
            if skip == 0 {
                plan.digests(tree)?
            } else {
                let values = match &self.values {
                    OracleValues::Owned(values) => values.as_slice(),
                    OracleValues::Shared(values) => *values,
                    OracleValues::Deferred(_) => unreachable!(),
                };
                let lanes = plan.leaf_bytes() / F128::NUM_BYTES;
                let group_size = 1usize << skip;
                let group_elems = group_size * lanes;
                let mut groups: Vec<usize> = plan.positions().map(|p| p >> skip).collect();
                groups.dedup();
                let mut group_digests = Vec::with_capacity(groups.len());
                for &group in &groups {
                    let start = group * group_elems;
                    let slice = values
                        .get(start..start + group_elems)
                        .ok_or(WhirError::Shape {
                            part: WhirPart::Leaves,
                            expected: start + group_elems,
                            actual: values.len(),
                        })?;
                    group_digests.push(deferred::build_pruned_group_digests(
                        suite, slice, lanes, skip,
                    )?);
                }
                plan.digests_with_pruned(tree, &groups, &group_digests)?
            }
        };
        Ok((leaves, digests))
    }

    /// Opened leaves as the little-endian lanes of their canonical bytes.
    fn leaves(&self, plan: &QueryPlan) -> Result<Leaves, WhirError> {
        let values = match &self.values {
            OracleValues::Owned(values) => values,
            OracleValues::Shared(values) => *values,
            OracleValues::Deferred(rows) => return rows.leaves(plan),
        };
        let mut lanes = try_vec(
            WhirPart::Leaves,
            checked_product(WhirPart::Leaves, &[plan.queries(), plan.leaf_bytes() >> 3])?,
        )?;
        let mut leaf = try_vec(WhirPart::Leaves, plan.leaf_bytes())?;
        leaf.resize(plan.leaf_bytes(), 0);
        for position in plan.positions() {
            Self::encode_leaf(values, position, &mut leaf)?;
            let (words, rest) = leaf.as_chunks::<8>();
            if !rest.is_empty() {
                return Err(WhirError::Shape {
                    part: WhirPart::Leaves,
                    expected: plan.leaf_bytes().next_multiple_of(8),
                    actual: plan.leaf_bytes(),
                });
            }
            lanes.extend(words.iter().map(|word| u64::from_le_bytes(*word)));
        }
        Leaves::new(lanes, plan.leaf_bytes() >> 3).ok_or(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 8,
            actual: plan.leaf_bytes(),
        })
    }

    fn encode_leaf<F: CanonicalBytes>(
        values: &[F],
        position: usize,
        leaf: &mut [u8],
    ) -> Result<(), WhirError> {
        let width = leaf.len() / F::NUM_BYTES;
        let start = checked_product(WhirPart::Leaves, &[position, width])?;
        let end = start.checked_add(width).ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
        let values = values.get(start..end).ok_or(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: end,
            actual: values.len(),
        })?;
        for (value, bytes) in values.iter().zip(leaf.chunks_exact_mut(F::NUM_BYTES)) {
            value.to_bytes_le(bytes);
        }
        Ok(())
    }
}

/// Evaluates authenticated level-zero leaves and sibling digests for an
/// arbitrary position set on a committed host state (complete or pruned).
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn query_committed_rows(
    plan: CommitPlan,
    rows: &[[u64; 4]],
    codeword: Option<&[F128]>,
    tree: &MerkleTree,
    positions: &[usize],
    level: usize,
) -> Result<(Leaves, Vec<DigestLanes>), WhirError> {
    let suite = plan.hash_suite();
    let leaves = 1usize
        .checked_shl(plan.code_log() as u32)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
    let leaf_bytes = checked_product(WhirPart::Leaves, &[plan.lanes(), F128::NUM_BYTES])?;
    let query_plan = QueryPlan::for_positions(leaves, leaf_bytes, positions, level)?;
    let values = match codeword {
        Some(slice) => OracleValues::Shared(slice),
        None => OracleValues::Deferred(DeferredRows::borrowed(rows, plan)),
    };
    let oracle = Oracle {
        values,
        tree: OracleTree::Shared(tree),
    };
    oracle.query(suite, &query_plan)
}

mod static_open;
#[cfg(test)]
use static_open::open_static_impl;
#[cfg(any(test, feature = "test-utils"))]
pub use static_open::open_static_with_schedule;
pub use static_open::{open_static, static_open_schedule};

mod join;
pub use join::{
    committed_open_schedule, open_committed, open_committed_backend_oracle,
    open_committed_backend_oracle_stream, open_committed_stream,
};
#[cfg(feature = "test-utils")]
pub use join::{
    open_committed_backend_oracle_with_selection, open_committed_selected_stream,
    open_committed_with_schedules, open_committed_with_selection,
};

mod snapshot;
pub(crate) use snapshot::{open_snapshot_pair, open_snapshot_pair_backend_oracle};

#[cfg(feature = "test-utils")]
pub mod fault;
#[cfg(test)]
mod johnson_tests;
#[cfg(all(test, feature = "test-utils"))]
pub(crate) mod join_tests;
#[cfg(test)]
mod static_tests;
#[cfg(test)]
mod tail_tests;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
