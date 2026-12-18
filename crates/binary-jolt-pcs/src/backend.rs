//! Backend seam for the level-zero trace commit and its opening query. PCS
//! validates the request, issues the one encode request and owns result
//! assembly and transcript order; a backend only encodes the packed rows,
//! authenticates the codeword and, when it retains them, reads the opening's
//! canonical leaves and sibling digests.

use crate::commit::StaticProverState;
use crate::levels::{
    JoinEncode, JoinTail, JoinedLevels, LevelEncode, LevelInduction, LevelSamples,
};
use crate::opening_search::GrindSite;
use crate::query::{LevelZeroQueryCapacity, LevelZeroQueryRequest, QueryReadback, QueryReply};
pub use crate::sample::{BridgeSamples, SampleTables};
use crate::{commit::power, merkle::MerkleTree, ntt::Encoder};
use binary_jolt_transcript::{
    schedule::{EndState, Run, Schedule as TranscriptSchedule},
    PreparedPow,
};
use binary_jolt_verifier::{
    commitment::{BitsGeometry, StaticGeometry},
    hash_suite::HashSuite,
    whir::{
        code::DomainTable,
        error::{WhirError, WhirPart},
        join_schedule::Selection,
        merkle::Digest,
        params::{OracleContext, ParameterSet, Queries, Schedule, TraceContext, TraceOpening},
    },
};
use jolt_field::F128;
use std::{convert::Infallible, error::Error, ops::Deref, sync::Arc};
use thiserror::Error;

mod commit;
pub use commit::{
    BackendCommitOutput, CheckedCommitShape, CommitBinding, CommitPlan, EncodeCommitRequest,
    HostOracle, OracleBinding, OwnedCommitInput,
};
pub(crate) use commit::{CheckedCommit, CommitRows};
mod fold;
pub use fold::{BridgeFoldTables, LevelZeroFold, LevelZeroFolds, TerminalFold};

/// A failed backend commit or opening. `Cleanup` keeps the primary failure as
/// its source and the cleanup fault as a separately traversable field.
#[derive(Debug, Error)]
pub enum PcsExecutionError<E> {
    #[error("WHIR protocol error: {0}")]
    Protocol(#[from] WhirError),
    #[error("WHIR backend error: {0}")]
    Backend(#[source] E),
    #[error("{original}; cleanup also failed: {cleanup}")]
    Cleanup {
        // `Self` rather than `PcsExecutionError<E>` keeps the derive from
        // inferring the recursive bound `Box<PcsExecutionError<E>>: Display`.
        #[source]
        original: Box<Self>,
        cleanup: E,
    },
}

impl From<PcsExecutionError<Infallible>> for WhirError {
    fn from(error: PcsExecutionError<Infallible>) -> Self {
        match error {
            PcsExecutionError::Protocol(error) => error,
            PcsExecutionError::Backend(never) => match never {},
            PcsExecutionError::Cleanup { cleanup, .. } => match cleanup {},
        }
    }
}

/// Runs one trace commit. `with_commit` owns the input before any backend
/// resource exists. An admitted execution calls `finish` once with commands
/// bound to the input; a preflight refusal returns its typed error without
/// calling `finish`.
pub trait CommitBackend {
    type Error: Error + Send + Sync + 'static;
    type Commands: CommitCommands<Error = Self::Error>;

    fn with_commit<R>(
        &mut self,
        input: OwnedCommitInput,
        finish: impl FnOnce(
            &mut Self::Commands,
            OwnedCommitInput,
        ) -> Result<R, PcsExecutionError<Self::Error>>,
    ) -> Result<R, PcsExecutionError<Self::Error>>;
}

pub trait CommitCommands {
    type Error;

    /// Encodes the request's rows and returns the whole codeword and tree.
    fn encode_commit(
        &mut self,
        request: EncodeCommitRequest,
    ) -> Result<HostOracle, PcsExecutionError<Self::Error>>;

    /// The commit samples `p̂(z_s)` of rows a backend holds, in point order.
    /// Commands whose rows PCS holds refuse it.
    fn commit_samples(
        &mut self,
        _request: CommitSampleRequest,
    ) -> Result<Vec<F128>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }
}

/// The commit samples of a backend's packed rows: the unscaled split tables
/// of the points over the `2 · rows` message values, bound to the commit's
/// oracle. Not `Clone`.
pub struct CommitSampleRequest {
    oracle_binding: OracleBinding,
    tables: SampleTables,
}

impl CommitSampleRequest {
    pub(crate) fn new(
        oracle_binding: OracleBinding,
        points: &[F128],
        rows: usize,
    ) -> Result<Self, WhirError> {
        let len = rows.checked_mul(2).ok_or(WhirError::LengthOverflow {
            part: WhirPart::CommitSamples,
        })?;
        let tables = SampleTables::answers(points, len.trailing_zeros() as usize)?;
        if !len.is_power_of_two() || tables.count() != points.len() || tables.len() != len {
            return Err(WhirError::Shape {
                part: WhirPart::CommitSamples,
                expected: len,
                actual: tables.len(),
            });
        }
        Ok(Self {
            oracle_binding,
            tables,
        })
    }

    pub fn is_for(&self, oracle_binding: &OracleBinding) -> bool {
        self.oracle_binding.is(oracle_binding)
    }

    /// Entry `t` of sample `s` weighs message value `t`, which is word pair
    /// `2(t mod 2)` of packed row `t/2`.
    pub fn tables(&self) -> &SampleTables {
        &self.tables
    }
}

/// Commands that can keep the level-zero codeword and tree where they were
/// encoded, returning only the root and a handle for the opening's one query.
pub trait BackendCommitCommands: CommitCommands {
    type Oracle: LevelZeroOracle<Error = Self::Error>;

    fn encode_commit_backend_oracle(
        &mut self,
        request: EncodeCommitRequest,
    ) -> Result<BackendCommitOutput<Self::Oracle>, PcsExecutionError<Self::Error>>;
}

/// A retained level-zero codeword and tree. `with_open` owns the handle before
/// any fallible opening work, runs the whole opening inside the backend's
/// scope and releases the retained storage when that scope ends, whatever
/// `finish` returned.
pub trait LevelZeroOracle: Sized {
    type Error: Error + Send + Sync + 'static;
    type Commands: LevelZeroQueries<Error = Self::Error>;

    fn with_open<R>(
        self,
        finish: impl FnOnce(&mut Self::Commands) -> Result<R, PcsExecutionError<Self::Error>>,
    ) -> Result<R, PcsExecutionError<Self::Error>>;
}

pub trait LevelZeroQueries {
    type Error;

    fn prepare_static(
        &mut self,
        _state: &StaticProverState,
    ) -> Result<Option<OracleBinding>, PcsExecutionError<Self::Error>> {
        Ok(None)
    }

    /// Switches fold states without disturbing the shared query submission order.
    fn select_static(&mut self, _active: bool) -> Result<(), PcsExecutionError<Self::Error>> {
        Err(WhirError::JoinFormatMismatch.into())
    }

    /// Request compact bridge coordinates and produce the Φ and split
    /// equality tables on the backend instead of receiving the tables.
    fn compact_bridges(&self) -> bool {
        false
    }

    fn keeps_scalar_levels(&self) -> bool {
        false
    }

    /// Refuses an oracle committed for a different numeric opening before
    /// the CPU opener mutates the transcript. Performs no device work.
    fn check_cpu_opening(&self) -> Result<(), PcsExecutionError<Self::Error>> {
        Ok(())
    }

    /// Reads the immutable rows of a commitment made from a backend-only source.
    fn read_opening_rows(
        &mut self,
        _rows: usize,
    ) -> Result<Vec<[u64; 4]>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// Reads the request's leaves and sibling digests from the oracle it
    /// binds. PCS issues one request per oracle the backend holds, after that
    /// level's position draw: level 0's, then, when
    /// [`Self::keeps_later_levels`] holds, each later level's.
    fn gather(
        &mut self,
        request: LevelZeroQueryRequest,
    ) -> Result<QueryReadback, PcsExecutionError<Self::Error>>;

    /// Enqueues a query that the prover can finish after submitting other work.
    /// Backends without deferred readback return the result immediately.
    fn enqueue_gather(
        &mut self,
        request: LevelZeroQueryRequest,
    ) -> Result<QueryReply, PcsExecutionError<Self::Error>> {
        self.gather(request).map(QueryReply::Ready)
    }

    /// Drains the deferred replies in submission order. The first deferred
    /// reply of the next batch has index zero.
    fn collect_gathers(&mut self) -> Result<Vec<QueryReadback>, PcsExecutionError<Self::Error>> {
        Ok(Vec::new())
    }

    /// Whether [`Self::search_grind`] may answer a site. The opening runs its
    /// schedule through the native executor, which offers each grind to the
    /// backend, only when this holds; otherwise the transcript grinds every site.
    fn searches_grinds(&self) -> bool {
        false
    }

    /// Searches the proof of work at `site` from `snapshot`. The opening grinds
    /// a declined site on the host, and checks an answered nonce before
    /// absorbing it.
    fn search_grind(
        &mut self,
        _site: GrindSite,
        _snapshot: &PreparedPow,
    ) -> Result<GrindSearch, PcsExecutionError<Self::Error>> {
        Ok(GrindSearch::Declined)
    }

    /// Whether the backend folds an affine level 0 from the trace rows it
    /// holds ([`Self::begin_level_zero`]). The opening then reads no rows.
    fn folds_level_zero(&self) -> bool {
        false
    }

    /// Whether the backend folds a two-point snapshot bridge from its resident rows.
    fn folds_snapshot_level_zero(&self) -> bool {
        false
    }

    /// Whether the backend can execute the transcript and numeric work of one
    /// complete affine level together.
    fn batches_affine_levels(&self) -> bool {
        false
    }

    /// Folds one level, leaving its message, weight and overflow in the same
    /// state as the last `bind_level_zero`. The schedule contains each private
    /// four-field affine record, its optional grind, and its two challenge
    /// draws. It has no initial value slots to seed. PCS replays the returned
    /// transcript receipt on the host before it requests the folded values.
    fn run_affine_level(
        &mut self,
        input: AffineLevelInput,
        _schedule: &TranscriptSchedule,
        _start: &EndState,
    ) -> Result<Run, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule {
            level: input.index(),
        }
        .into())
    }

    /// Executes a full scalar level or the closing rounds on the held terminal state.
    /// PCS verifies the nonce and challenge receipt before continuing.
    fn run_scalar_window(
        &mut self,
        _input: Option<AffineLevelInput>,
        _schedule: &TranscriptSchedule,
        _start: &EndState,
    ) -> Result<Run, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// Writes the bridge weight of `request` beside the held rows and returns
    /// the record `u_0, u_2, e_0, e_1` of level 0's first affine round.
    fn begin_level_zero(
        &mut self,
        _request: LevelZeroFold,
    ) -> Result<[F128; 4], PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// Folds the current round at the challenges `a, b` and returns the next
    /// round's record, or `None` after the last round.
    fn bind_level_zero(
        &mut self,
        _challenges: [F128; 2],
    ) -> Result<Option<[F128; 4]>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// Whether the backend handles a scalar level 0 from the trace rows it holds,
    /// including the bridge of a level with zero rounds.
    fn folds_level_zero_scalar(&self) -> bool {
        false
    }

    /// Writes the bridge weight beside the held rows and returns the first
    /// scalar record `u_0, u_2`, or `None` when the level has zero rounds.
    fn begin_level_zero_scalar(
        &mut self,
        _request: LevelZeroFold,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// Starts the scalar rounds of a kept induction or joined level.
    fn begin_scalar_level(
        &mut self,
        input: AffineLevelInput,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule {
            level: input.index(),
        }
        .into())
    }

    /// Folds the current round at `challenge` and returns the next scalar
    /// record, or `None` after the last round.
    fn bind_level_zero_scalar(
        &mut self,
        _challenge: F128,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// The folded message, weight and overflow after the last round. After
    /// [`Self::begin_level`] this ends the current level. A scalar level
    /// returns an empty overflow.
    fn finish_level_zero(&mut self) -> Result<LevelZeroFolds, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// Starts scalar closing from the terminal fold, or declines without
    /// consuming it. The proof discloses only the final message and overflow.
    fn finish_terminal(
        &mut self,
        _rounds: usize,
        _scheduled: bool,
    ) -> Result<Option<TerminalFold>, PcsExecutionError<Self::Error>> {
        Ok(None)
    }

    /// Whether the backend also keeps levels `1..` of `schedule` after its
    /// level-0 fold, so that no folded message leaves it before the last
    /// level ([`crate::levels`]). PCS asks once, before
    /// [`Self::begin_level_zero`], when each subsequent level before the
    /// final export folds affinely.
    fn keeps_later_levels(&mut self, _schedule: &Schedule) -> bool {
        false
    }

    /// Plans retained affine levels through `export_level`, where PCS reads
    /// the folded message and weight. At a joined entrance the common query
    /// count replaces the level's ordinary positions draw.
    fn keeps_affine_prefix(
        &mut self,
        schedule: &Schedule,
        export_level: usize,
        entrance_queries: Option<usize>,
    ) -> bool {
        entrance_queries.is_none()
            && export_level.checked_add(1) == Some(schedule.levels().len())
            && self.keeps_later_levels(schedule)
    }

    /// Ends a kept level's rounds with the folded message and weight held
    /// for the next level, and returns only the overflow.
    fn finish_kept_level(&mut self) -> Result<Vec<F128>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule { level: 0 }.into())
    }

    /// Encodes the held message as `request`'s oracle and returns its root.
    fn encode_level(
        &mut self,
        request: LevelEncode<'_>,
    ) -> Result<Digest, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule {
            level: request.index(),
        }
        .into())
    }

    /// The held message's answers at `request`'s points, in point order.
    fn level_samples(
        &mut self,
        request: LevelSamples,
    ) -> Result<Vec<F128>, PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule {
            level: request.index(),
        }
        .into())
    }

    /// Adds `request`'s induced weight to the held weight and returns the
    /// record of the level's first affine round; [`Self::bind_level_zero`]
    /// then folds its rounds.
    fn begin_level(
        &mut self,
        request: LevelInduction,
    ) -> Result<[F128; 4], PcsExecutionError<Self::Error>> {
        Err(WhirError::InvalidSchedule {
            level: request.index(),
        }
        .into())
    }

    /// Whether the backend keeps a committed join's trace levels through its
    /// entrance, the joined oracle and every tail level after its level-0
    /// fold ([`crate::levels::JoinedLevels`]). PCS asks once, before
    /// [`Self::begin_level_zero`], in place of [`Self::keeps_later_levels`],
    /// and only when every level it would keep folds affinely. The trace
    /// levels then run as kept levels; the entrance's folded message and
    /// weight stay held, and only its overflow returns.
    fn keeps_joined_levels(&mut self, _levels: &JoinedLevels<'_>) -> bool {
        false
    }

    /// Whether the kept join accepts sparse induction for its static entrance.
    fn induces_static_join(&self) -> bool {
        false
    }

    /// Encodes the joined oracle from the held trace entrance message and
    /// `request`'s static message and returns its root. The tail's levels
    /// then take indices from 0: [`Self::level_samples`] at index 0 answers
    /// from the joined message.
    fn encode_join(
        &mut self,
        _request: JoinEncode<'_>,
    ) -> Result<Digest, PcsExecutionError<Self::Error>> {
        Err(WhirError::JoinFormatMismatch.into())
    }

    /// Builds the joined weight and returns the record of the tail level 0's
    /// first affine round; [`Self::bind_level_zero`] then folds its rounds.
    fn begin_join(
        &mut self,
        _request: JoinTail,
    ) -> Result<[F128; 4], PcsExecutionError<Self::Error>> {
        Err(WhirError::JoinFormatMismatch.into())
    }
}

/// Numeric initialization of an affine fold batch.
pub enum AffineLevelInput {
    Zero(LevelZeroFold),
    Induced(LevelInduction),
    Joined(JoinTail),
}

impl AffineLevelInput {
    pub fn index(&self) -> usize {
        match self {
            Self::Zero(_) | Self::Joined(_) => 0,
            Self::Induced(request) => request.index(),
        }
    }
}

/// A backend's reply to a grind offered through [`LevelZeroQueries::search_grind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrindSearch {
    /// The backend leaves the site to the host grind.
    Declined,
    /// The search ran: the least passing nonce, as
    /// [`OpeningSearch::search`](crate::opening_search::OpeningSearch::search)
    /// returns it, or `None` only if the nonce domain is exhausted.
    Answered(Option<u32>),
}

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
#[path = "backend_tests.rs"]
pub(crate) mod tests;
