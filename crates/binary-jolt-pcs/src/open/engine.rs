use super::{Oracle, OracleBinding, StaticProverState};
use crate::backend::{
    AffineLevelInput, GrindSearch, LevelZeroFold, LevelZeroFolds, LevelZeroQueries,
    PcsExecutionError, TerminalFold,
};
use crate::levels::{
    JoinEncode, JoinTail, JoinedLevels, LevelEncode, LevelInduction, LevelSamples,
};
use crate::measure;
use crate::opening_search::GrindSite;
use crate::query::{
    LevelZeroQueryCapacity, LevelZeroQueryRequest, QueryPlan, QueryReadback, QueryReply, QueryShape,
};
use binary_jolt_transcript::{
    schedule::{EndState, Run, Schedule as TranscriptSchedule},
    PreparedPow,
};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::{
    error::{WhirError, WhirPart},
    merkle::{Digest, DigestLanes, Leaves},
    params::{Level, Schedule},
};
use jolt_field::F128;
use std::convert::Infallible;

#[cfg(feature = "test-utils")]
use super::fault::{self, Point};

pub(super) struct QueriedOracle<R> {
    pub(super) witness: QueryWitness,
    pub(super) old: R,
}

pub(super) enum QueryWitness {
    Ready(Leaves, Vec<DigestLanes>),
    Deferred {
        level: usize,
        slot: usize,
        shape: QueryShape,
        leaf_bytes: usize,
        sibling_bytes: usize,
    },
}

impl QueryWitness {
    pub(super) fn resolve(
        self,
        replies: &mut [Option<QueryReadback>],
    ) -> Result<(Leaves, Vec<DigestLanes>), WhirError> {
        match self {
            Self::Ready(leaves, digests) => Ok((leaves, digests)),
            Self::Deferred {
                level, slot, shape, ..
            } => {
                let reply = replies
                    .get_mut(slot)
                    .and_then(Option::take)
                    .ok_or(WhirError::InvalidSchedule { level })?;
                reply.checked(shape)
            }
        }
    }
}

pub(super) enum Current<'a> {
    Host(Oracle<'a>),
    BackendOracle { oracle_binding: OracleBinding },
}

pub(super) struct HostEngine<'a, E> {
    commands: Option<&'a mut dyn LevelZeroQueries<Error = E>>,
    deferred: usize,
    static_active: bool,
}

impl HostEngine<'_, Infallible> {
    pub(super) fn host() -> Self {
        Self::without_oracle()
    }
}

impl<'a, E> HostEngine<'a, E> {
    pub(super) fn new(commands: &'a mut dyn LevelZeroQueries<Error = E>) -> Self {
        Self {
            commands: Some(commands),
            deferred: 0,
            static_active: false,
        }
    }

    pub(super) fn without_oracle() -> Self {
        Self {
            commands: None,
            deferred: 0,
            static_active: false,
        }
    }

    /// Whether the backend may answer grinds; see [`LevelZeroQueries::searches_grinds`].
    pub(super) fn searches_grinds(&self) -> bool {
        self.commands
            .as_ref()
            .is_some_and(|commands| commands.searches_grinds())
    }

    pub(super) fn batches_affine_levels(&self) -> bool {
        self.commands
            .as_ref()
            .is_some_and(|commands| commands.batches_affine_levels())
    }

    pub(super) fn run_affine_level(
        &mut self,
        input: AffineLevelInput,
        schedule: &TranscriptSchedule,
        start: &EndState,
    ) -> Result<Run, PcsExecutionError<E>> {
        self.backend()?.run_affine_level(input, schedule, start)
    }

    pub(super) fn run_scalar_window(
        &mut self,
        input: Option<AffineLevelInput>,
        schedule: &TranscriptSchedule,
        start: &EndState,
    ) -> Result<Run, PcsExecutionError<E>> {
        self.backend()?.run_scalar_window(input, schedule, start)
    }

    /// Offers a grind to the backend; declined when there is none.
    pub(super) fn search_grind(
        &mut self,
        site: GrindSite,
        snapshot: &PreparedPow,
    ) -> Result<GrindSearch, PcsExecutionError<E>> {
        match self.commands.as_mut() {
            Some(commands) => commands.search_grind(site, snapshot),
            None => Ok(GrindSearch::Declined),
        }
    }

    pub(super) fn prepare_static(
        &mut self,
        state: &StaticProverState,
    ) -> Result<Option<OracleBinding>, PcsExecutionError<E>> {
        match self.commands.as_mut() {
            Some(commands) => commands.prepare_static(state),
            None => Ok(None),
        }
    }

    pub(super) fn select_static(&mut self, active: bool) -> Result<(), PcsExecutionError<E>> {
        if active != self.static_active {
            self.backend()?.select_static(active)?;
            self.static_active = active;
        }
        Ok(())
    }

    pub(super) fn compact_bridges(&self) -> bool {
        self.commands
            .as_ref()
            .is_some_and(|commands| commands.compact_bridges())
    }

    pub(super) fn keeps_scalar_levels(&self) -> bool {
        self.commands
            .as_ref()
            .is_some_and(|commands| commands.keeps_scalar_levels())
    }

    fn backend(&mut self) -> Result<&mut dyn LevelZeroQueries<Error = E>, WhirError> {
        match self.commands.as_mut() {
            Some(commands) => Ok(&mut **commands),
            None => Err(WhirError::InvalidSchedule { level: 0 }),
        }
    }

    pub(super) fn begin_level_zero(
        &mut self,
        request: LevelZeroFold,
    ) -> Result<[F128; 4], PcsExecutionError<E>> {
        self.backend()?.begin_level_zero(request)
    }

    pub(super) fn bind_level_zero(
        &mut self,
        challenges: [F128; 2],
    ) -> Result<Option<[F128; 4]>, PcsExecutionError<E>> {
        self.backend()?.bind_level_zero(challenges)
    }

    pub(super) fn begin_scalar_level(
        &mut self,
        input: AffineLevelInput,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<E>> {
        self.backend()?.begin_scalar_level(input)
    }

    pub(super) fn begin_level_zero_scalar(
        &mut self,
        request: LevelZeroFold,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<E>> {
        self.backend()?.begin_level_zero_scalar(request)
    }

    pub(super) fn bind_level_zero_scalar(
        &mut self,
        challenge: F128,
    ) -> Result<Option<[F128; 2]>, PcsExecutionError<E>> {
        self.backend()?.bind_level_zero_scalar(challenge)
    }

    pub(super) fn finish_level_zero(&mut self) -> Result<LevelZeroFolds, PcsExecutionError<E>> {
        self.backend()?.finish_level_zero()
    }

    pub(super) fn finish_terminal(
        &mut self,
        rounds: usize,
        scheduled: bool,
    ) -> Result<Option<TerminalFold>, PcsExecutionError<E>> {
        self.backend()?.finish_terminal(rounds, scheduled)
    }

    pub(super) fn keeps_affine_prefix(
        &mut self,
        schedule: &Schedule,
        export_level: usize,
        entrance_queries: Option<usize>,
    ) -> bool {
        self.commands.as_mut().is_some_and(|commands| {
            commands.keeps_affine_prefix(schedule, export_level, entrance_queries)
        })
    }

    pub(super) fn keeps_joined_levels(&mut self, levels: &JoinedLevels<'_>) -> bool {
        self.commands
            .as_mut()
            .is_some_and(|commands| commands.keeps_joined_levels(levels))
    }

    pub(super) fn induces_static_join(&self) -> bool {
        self.commands
            .as_ref()
            .is_some_and(|commands| commands.induces_static_join())
    }

    pub(super) fn encode_join(
        &mut self,
        request: JoinEncode<'_>,
    ) -> Result<Digest, PcsExecutionError<E>> {
        self.backend()?.encode_join(request)
    }

    pub(super) fn begin_join(
        &mut self,
        request: JoinTail,
    ) -> Result<[F128; 4], PcsExecutionError<E>> {
        self.backend()?.begin_join(request)
    }

    pub(super) fn finish_kept_level(&mut self) -> Result<Vec<F128>, PcsExecutionError<E>> {
        self.backend()?.finish_kept_level()
    }

    pub(super) fn encode_level(
        &mut self,
        request: LevelEncode<'_>,
    ) -> Result<Digest, PcsExecutionError<E>> {
        self.backend()?.encode_level(request)
    }

    pub(super) fn level_samples(
        &mut self,
        request: LevelSamples,
    ) -> Result<Vec<F128>, PcsExecutionError<E>> {
        self.backend()?.level_samples(request)
    }

    pub(super) fn begin_level(
        &mut self,
        request: LevelInduction,
    ) -> Result<[F128; 4], PcsExecutionError<E>> {
        self.backend()?.begin_level(request)
    }

    pub(super) fn gather(
        &mut self,
        oracle: Current<'a>,
        suite: HashSuite,
        level: &Level,
        index: usize,
        positions: &[usize],
        capacity: LevelZeroQueryCapacity,
    ) -> Result<QueriedOracle<Option<Oracle<'a>>>, PcsExecutionError<E>> {
        let _site = measure::site("query_gather", index, None);
        let capacity = match &oracle {
            Current::BackendOracle { oracle_binding } => oracle_binding.capacity(),
            Current::Host(_) => capacity,
        };
        let plan = {
            let _site = measure::site("sibling_plan", index, None);
            QueryPlan::with_capacity(level, index, positions, capacity)?
        };
        self.query_with_suite(oracle, plan, suite)
    }

    #[cfg(test)]
    pub(super) fn query(
        &mut self,
        oracle: Current<'a>,
        plan: QueryPlan,
    ) -> Result<QueriedOracle<Option<Oracle<'a>>>, PcsExecutionError<E>> {
        self.query_with_suite(oracle, plan, HashSuite::default())
    }

    pub(super) fn query_with_suite(
        &mut self,
        oracle: Current<'a>,
        plan: QueryPlan,
        suite: HashSuite,
    ) -> Result<QueriedOracle<Option<Oracle<'a>>>, PcsExecutionError<E>> {
        let index = plan.level_index();
        #[cfg(feature = "test-utils")]
        if matches!(&oracle, Current::Host(_)) {
            fault::at(Point::HostQuery(index))?;
        }
        match oracle {
            Current::Host(oracle) => {
                let (leaves, digests) = oracle.query(suite, &plan)?;
                Ok(QueriedOracle {
                    witness: QueryWitness::Ready(leaves, digests),
                    old: Some(oracle),
                })
            }
            Current::BackendOracle { oracle_binding } => {
                let request = LevelZeroQueryRequest::from_plan(oracle_binding, plan)?;
                let shape = request.shape();
                let leaf_bytes = request
                    .queries()
                    .checked_mul(request.leaf_words())
                    .and_then(|words| words.checked_mul(8))
                    .ok_or(WhirError::LengthOverflow {
                        part: WhirPart::Leaves,
                    })?;
                let sibling_bytes =
                    request
                        .siblings()
                        .checked_mul(32)
                        .ok_or(WhirError::LengthOverflow {
                            part: WhirPart::Digests,
                        })?;
                let reply = {
                    let _site = measure::site("level_zero_gather", index, None);
                    self.commands
                        .as_mut()
                        .ok_or(WhirError::InvalidSchedule { level: index })?
                        .enqueue_gather(request)?
                };
                let witness = match reply {
                    QueryReply::Ready(reply) => {
                        let (leaves, digests) = reply.checked(shape)?;
                        QueryWitness::Ready(leaves, digests)
                    }
                    QueryReply::Deferred(slot) => {
                        if slot != self.deferred {
                            return Err(WhirError::InvalidSchedule { level: index }.into());
                        }
                        self.deferred += 1;
                        QueryWitness::Deferred {
                            level: index,
                            slot,
                            shape,
                            leaf_bytes,
                            sibling_bytes,
                        }
                    }
                };
                Ok(QueriedOracle { witness, old: None })
            }
        }
    }

    pub(super) fn collect_gathers(
        &mut self,
    ) -> Result<Vec<Option<QueryReadback>>, PcsExecutionError<E>> {
        if self.deferred == 0 {
            return Ok(Vec::new());
        }
        let replies = self.backend()?.collect_gathers()?;
        let expected = std::mem::take(&mut self.deferred);
        if replies.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected,
                actual: replies.len(),
            }
            .into());
        }
        Ok(replies.into_iter().map(Some).collect())
    }
}

impl super::ProverState {
    /// Opens a host commitment with the supplied nonce search at positions sites.
    /// The host executor checks and absorbs each returned nonce.
    pub fn open_with_positions_search<
        T: super::PreparedTranscript,
        S: crate::opening_search::OpeningSearch,
    >(
        self,
        opening: &super::BitsOpening<'_>,
        transcript: &mut T,
        search: &mut S,
    ) -> Result<super::WhirOpeningProof, PcsExecutionError<S::Error>> {
        let context = self.core.context.clone();
        let Self {
            core,
            codeword,
            tree,
        } = self;
        let oracle = Current::Host(Oracle::level_zero(&core, codeword, tree)?);
        let mut spans = crate::measure::Spans::default();
        super::open_impl(
            context,
            core,
            HostEngine::without_oracle(),
            oracle,
            opening,
            transcript,
            Some(search),
            &mut |event| spans.observe(event),
            super::Collect,
        )
    }
}
