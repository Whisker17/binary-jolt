use super::interpolation::coefficients_from_address_nodes;
use super::validation::check_address_points;
use super::{
    ChunkFinish, ChunkPlanId, ChunkProductError, ChunkRound, ChunkRoundPlan,
    InternalChunkSchedule as ChunkSchedule, ProductWeightPlan, State, TERM_LANES,
};
use crate::round::eq::eq_table;
use crate::source::GroupPlan;
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::SumcheckError;
use std::error::Error as StdError;

/// Dense-product reply: `p(0)`, the degree-`d+1` coefficient, then
/// `p(2)..p(d)`, where `p(X) = sum_pairs W(X) product_c Ra_c(X)`.
/// Only the first `d+1` lanes are read; `p(1)` is recovered from the input claim.
pub type DenseProductSums = [F128; TERM_LANES];

/// Dense-weight chunk product with externally evaluated sums. It uses
/// [`super::ChunkSchedule`] and owns reconstruction and transition checks for
/// the CPU dense adapter. The evaluator owns W and binds it along with the
/// chunk tables; no dense W is retained by this engine.
pub struct ChunkDenseEngine {
    d: usize,
    schedule: ChunkSchedule,
}

impl ChunkDenseEngine {
    /// Checks chunk geometry before allocating lookup tables. W storage and
    /// its exact cycle length are the evaluator's responsibility.
    pub fn new(
        group: &GroupPlan,
        points: Vec<Vec<F128>>,
    ) -> Result<(Self, ChunkRoundPlan), ChunkProductError> {
        let d = check_address_points(group.widths(), &points)?;
        let cycles = group.cycles();
        if cycles < 2 || !cycles.is_power_of_two() {
            return Err(ChunkProductError::Cycles { cycles });
        }
        let id = ChunkPlanId::issue()?;
        let plan = ChunkRoundPlan {
            id,
            group: group.clone(),
            tables: points.iter().map(|point| eq_table(point, None)).collect(),
            weight: ProductWeightPlan::Dense,
        };
        Ok((
            Self {
                d,
                schedule: ChunkSchedule::new(id, cycles.trailing_zeros() as usize),
            },
            plan,
        ))
    }

    pub fn num_rounds(&self) -> usize {
        self.schedule.log_t
    }

    /// Checks the transition before invoking the evaluator. A callback or
    /// reconstruction error permanently fails the engine; malformed round
    /// order or bind presence is refused before it changes state.
    pub fn prove_round<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
        evaluate: impl FnOnce(&ChunkRound) -> Result<DenseProductSums, E>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.prove_round_with(bind, round, |request| {
            evaluate(request).map(|sums| (sums, claim))
        })
    }

    /// [`prove_round`](Self::prove_round) for a caller whose round claim is
    /// known only with the evaluation's reply: `evaluate` returns the sums and
    /// the claim.
    pub fn prove_round_with<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: Option<F128>,
        round: usize,
        evaluate: impl FnOnce(&ChunkRound) -> Result<(DenseProductSums, F128), E>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let pending = self.start_round(bind, round)?;
        let (sums, claim) = evaluate(pending.request()).map_err(SumcheckError::backend)?;
        pending.complete(sums, claim)
    }

    pub fn start_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<PendingDenseRound<'_>, SumcheckError<F128>> {
        let request = self.schedule.round(round, bind)?;
        Ok(PendingDenseRound {
            engine: self,
            request,
        })
    }

    /// Evaluates the last bind and retains only `(W(r), chunks(r))` after
    /// checking the chunk count. The evaluator releases its weight storage.
    pub fn finish_rounds<T, E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: F128,
        evaluate: impl FnOnce(&ChunkFinish) -> Result<((F128, Vec<F128>), T), E>,
    ) -> Result<T, SumcheckError<F128>> {
        let pending = self.start_finish(bind)?;
        let (values, output) = evaluate(pending.request()).map_err(SumcheckError::backend)?;
        pending.complete(values)?;
        Ok(output)
    }

    pub fn start_finish(
        &mut self,
        bind: F128,
    ) -> Result<PendingDenseFinish<'_>, SumcheckError<F128>> {
        let request = self.schedule.finish(bind)?;
        Ok(PendingDenseFinish {
            engine: self,
            request,
        })
    }

    pub fn final_values(&self) -> Result<(F128, Vec<F128>), ChunkProductError> {
        self.schedule.state.final_values()
    }
}

/// Exclusive dense round request. An abandoned guard leaves its engine failed.
pub struct PendingDenseRound<'a> {
    engine: &'a mut ChunkDenseEngine,
    request: ChunkRound,
}
impl PendingDenseRound<'_> {
    pub fn request(&self) -> &ChunkRound {
        &self.request
    }
    pub fn complete(
        self,
        sums: DenseProductSums,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let Self { engine, request } = self;
        let round = request.round();
        let coefficients = coefficients_from_address_nodes(
            engine.d + 1,
            sums[0],
            sums[1],
            claim + sums[0],
            &sums[2..=engine.d],
        )?;
        engine
            .schedule
            .state
            .complete_round(engine.schedule.log_t, round);
        Ok(UnivariatePoly::new(coefficients))
    }
}

/// Exclusive dense terminal request, completed with weight and chunk scalars.
pub struct PendingDenseFinish<'a> {
    engine: &'a mut ChunkDenseEngine,
    request: ChunkFinish,
}
impl PendingDenseFinish<'_> {
    pub fn request(&self) -> &ChunkFinish {
        &self.request
    }
    pub fn complete(self, (weight, chunks): (F128, Vec<F128>)) -> Result<(), SumcheckError<F128>> {
        let engine = self.engine;
        if chunks.len() != engine.d {
            return Err(SumcheckError::backend(ChunkProductError::Reply {
                expected: engine.d,
                actual: chunks.len(),
            }));
        }
        engine.schedule.state = State::Finished((weight, chunks));
        Ok(())
    }
}
