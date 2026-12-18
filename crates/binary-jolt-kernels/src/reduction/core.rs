use super::cpu::CpuReductionTables;
use super::ReductionError;
use crate::error::BinaryJoltKernelError;
use crate::round::eq::{bind_eq, eq_round, eq_table, split_eq};
use crate::round::RoundError;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::error::Error as StdError;

/// One input equality claim, selecting an input table and a low-variable-first
/// point. Its defining equality sum is required of the
/// caller, not checked by construction. A false claim produces messages of
/// another polynomial and is detected by the verifier's final batched check,
/// except when its coefficient is zero or legs at one point cancel.
/// [`ReductionCore::check_claims`] diagnoses each individual leg instead.
#[derive(Clone, Debug)]
pub struct ReductionLeg {
    pub table: usize,
    pub point: Vec<F128>,
    pub coefficient: F128,
    pub claim: F128,
}

struct LegState {
    table: usize,
    point: Vec<F128>,
    coefficient: F128,
    quotient: F128,
    claim: F128,
    eq: GruenSplitEqPolynomial<F128>,
    q: [F128; 2],
}

enum State {
    Round(usize),
    LastBind,
    Finished(Vec<F128>),
    Failed,
}

/// One leg's equality suffix for a difference-sum reply. The equality prefix
/// scalar stays in BK, including when it is zero. `inner[j % inner.len()] *
/// outer[j / inner.len()]` weights current pair j.
pub struct ReductionRoundLeg<'a> {
    table: usize,
    point: &'a [F128],
    inner: &'a [F128],
    outer: &'a [F128],
}

impl<'a> ReductionRoundLeg<'a> {
    pub fn table(&self) -> usize {
        self.table
    }
    /// The original public point, for a backend that retains its own factors.
    pub fn point(&self) -> &[F128] {
        self.point
    }
    pub fn inner(&self) -> &'a [F128] {
        self.inner
    }
    pub fn outer(&self) -> &'a [F128] {
        self.outer
    }
}

/// Checked numerical work for one reduction round. Apply `bind` to each
/// distinct table once before summing its current even/odd differences.
/// Replies contain one difference sum per leg, in `legs()` order.
pub struct ReductionRound<'a> {
    round: usize,
    bind: Option<F128>,
    length: usize,
    tables: usize,
    legs: Vec<ReductionRoundLeg<'a>>,
}

impl<'a> ReductionRound<'a> {
    pub fn round(&self) -> usize {
        self.round
    }
    pub fn bind(&self) -> Option<F128> {
        self.bind
    }
    pub fn length(&self) -> usize {
        self.length
    }
    pub fn tables(&self) -> usize {
        self.tables
    }
    pub fn legs(&self) -> &[ReductionRoundLeg<'a>] {
        &self.legs
    }
}

/// Last bind of every distinct table. Return one scalar in original table order
/// and release the numerical table banks before reporting successful completion.
pub struct ReductionFinish {
    bind: F128,
    tables: usize,
}

impl ReductionFinish {
    pub fn bind(&self) -> F128 {
        self.bind
    }
    pub fn tables(&self) -> usize {
        self.tables
    }
}

/// Bookkeeping and message reconstruction for equality-weighted dense tables.
/// Evaluators own storage; this engine owns quotient claims and split equalities.
pub struct ReductionEngine {
    tables: usize,
    legs: Vec<LegState>,
    rounds: usize,
    state: State,
}

impl ReductionEngine {
    /// Checks table/point geometry and the eight-leg bound. Input claims are
    /// defining equality sums supplied by the caller, as for [`ReductionCore::new`].
    pub fn new(
        tables: usize,
        cycles: usize,
        legs: Vec<ReductionLeg>,
    ) -> Result<Self, ReductionError> {
        Self::check_leg_count(legs.len())?;
        if tables == 0 || !cycles.is_power_of_two() {
            return Err(ReductionError::TableLength {
                table: 0,
                actual: if tables == 0 { 0 } else { cycles },
                expected: None,
            });
        }
        let rounds = cycles.ilog2() as usize;
        let mut checked = Vec::with_capacity(legs.len());
        for (
            leg,
            ReductionLeg {
                table,
                point,
                coefficient,
                claim,
            },
        ) in legs.into_iter().enumerate()
        {
            if table >= tables {
                return Err(ReductionError::LegTable { leg, table, tables });
            }
            if point.len() != rounds {
                return Err(ReductionError::LegPoint {
                    leg,
                    actual: point.len(),
                    expected: rounds,
                });
            }
            let eq = split_eq(&point, None)?;
            checked.push(LegState {
                table,
                point,
                coefficient,
                quotient: claim,
                claim,
                eq,
                q: [F128::from_raw(0); 2],
            });
        }
        if rounds == 0 {
            return Err(ReductionError::Round(RoundError::EmptyPoint));
        }
        Ok(Self {
            tables,
            legs: checked,
            rounds,
            state: State::Round(0),
        })
    }

    fn check_leg_count(count: usize) -> Result<(), ReductionError> {
        if count > 8 {
            return Err(ReductionError::LegCount { count });
        }
        Ok(())
    }

    pub fn num_rounds(&self) -> usize {
        self.rounds
    }

    pub fn final_values(&self) -> Result<&[F128], ReductionError> {
        match &self.state {
            State::Finished(values) => Ok(values),
            _ => Err(ReductionError::Unfinished),
        }
    }

    fn bind_legs(&mut self, challenge: F128) -> Result<(), RoundError> {
        for leg in &mut self.legs {
            leg.quotient = leg.q[0] + challenge * leg.q[1];
            bind_eq(&mut leg.eq, challenge)?;
        }
        Ok(())
    }

    /// Invalid order/bind presence is refused before evaluation. Once a callback
    /// is entered, its failure, reply arity or reconstruction failure poisons
    /// this engine; a later call cannot publish or retry that operation.
    pub fn prove_round<E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
        evaluate: impl FnOnce(&ReductionRound<'_>) -> Result<Vec<F128>, E>,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let pending = self.start_round(bind, round, previous_claim)?;
        let sums = evaluate(&pending.request()).map_err(SumcheckError::backend)?;
        pending.complete(sums)
    }

    /// Starts one checked operation. Dropping its guard leaves the engine
    /// failed; only consuming the guard with a checked reply advances it.
    pub fn start_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<PendingReductionRound<'_>, SumcheckError<F128>> {
        let State::Round(expected) = self.state else {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.rounds,
                got: round,
            });
        };
        if round != expected {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "reduction previous challenge",
            });
        }
        self.state = State::Failed;
        if let Some(challenge) = bind {
            self.bind_legs(challenge)?;
        }
        Ok(PendingReductionRound {
            engine: self,
            round,
            bind,
            previous_claim,
        })
    }

    /// Accepts the last bind once. Numerical storage must be retired inside the
    /// evaluator; only checked table scalars remain observable through this engine.
    pub fn finish_rounds<T, E: StdError + Send + Sync + 'static>(
        &mut self,
        bind: F128,
        evaluate: impl FnOnce(&ReductionFinish) -> Result<(Vec<F128>, T), E>,
    ) -> Result<T, SumcheckError<F128>> {
        let pending = self.start_finish(bind)?;
        let (values, output) = evaluate(&pending.request()).map_err(SumcheckError::backend)?;
        pending.complete(values)?;
        Ok(output)
    }

    /// Begins the final bind, retaining the engine until its reply is checked.
    pub fn start_finish(
        &mut self,
        bind: F128,
    ) -> Result<PendingReductionFinish<'_>, SumcheckError<F128>> {
        if !matches!(self.state, State::LastBind) {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "reduction final challenge",
            });
        }
        self.state = State::Failed;
        self.bind_legs(bind)?;
        Ok(PendingReductionFinish { engine: self, bind })
    }
}

/// Exclusive pending reduction round. An abandoned operation stays failed.
pub struct PendingReductionRound<'a> {
    engine: &'a mut ReductionEngine,
    round: usize,
    bind: Option<F128>,
    previous_claim: F128,
}

impl PendingReductionRound<'_> {
    pub fn request(&self) -> ReductionRound<'_> {
        ReductionRound {
            round: self.round,
            bind: self.bind,
            length: 1_usize << (self.engine.rounds - self.round),
            tables: self.engine.tables,
            legs: self
                .engine
                .legs
                .iter()
                .map(|leg| ReductionRoundLeg {
                    table: leg.table,
                    point: &leg.point,
                    inner: leg.eq.e_in_current(),
                    outer: leg.eq.e_out_current(),
                })
                .collect(),
        }
    }

    pub fn complete(self, sums: Vec<F128>) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let Self {
            engine,
            round,
            previous_claim,
            ..
        } = self;
        if sums.len() != engine.legs.len() {
            return Err(BinaryJoltKernelError::from(ReductionError::Reply {
                expected: engine.legs.len(),
                actual: sums.len(),
            })
            .into());
        }
        let mut coefficients = [F128::from_raw(0); 3];
        for (leg, b) in engine.legs.iter_mut().zip(sums) {
            leg.q = [leg.quotient + leg.point[round] * b, b];
            let message = eq_round(&leg.eq)?.gruen_mul(&leg.q);
            for (dest, &coefficient) in coefficients.iter_mut().zip(message.coefficients()) {
                *dest += leg.coefficient * coefficient;
            }
        }
        let actual = coefficients[1] + coefficients[2];
        if actual != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            });
        }
        engine.state = if round + 1 == engine.rounds {
            State::LastBind
        } else {
            State::Round(round + 1)
        };
        Ok(UnivariatePoly::new(coefficients.to_vec()))
    }
}

/// Exclusive pending terminal bind. Publication requires every table scalar.
pub struct PendingReductionFinish<'a> {
    engine: &'a mut ReductionEngine,
    bind: F128,
}

impl PendingReductionFinish<'_> {
    pub fn request(&self) -> ReductionFinish {
        ReductionFinish {
            bind: self.bind,
            tables: self.engine.tables,
        }
    }

    pub fn complete(self, values: Vec<F128>) -> Result<(), SumcheckError<F128>> {
        if values.len() != self.engine.tables {
            return Err(BinaryJoltKernelError::from(ReductionError::Reply {
                expected: self.engine.tables,
                actual: values.len(),
            })
            .into());
        }
        self.engine.legs = Vec::new();
        self.engine.state = State::Finished(values);
        Ok(())
    }
}

/// CPU storage adapter for equality-weighted claim reduction. Distinct tables
/// bind once even when several legs share them; points are low-variable-first.
pub struct ReductionCore {
    engine: ReductionEngine,
    tables: CpuReductionTables,
}

impl ReductionCore {
    /// Accept at most eight legs and equally sized power-of-two tables of at
    /// least two entries. Claims must equal `sum_j eq(point,j)*table[j]`.
    /// The verifier checks the final batched statement; zero coefficients or
    /// cancelling legs can hide an individual false claim. `check_claims`
    /// diagnoses each leg before proving instead.
    pub fn new(tables: Vec<Vec<F128>>, legs: Vec<ReductionLeg>) -> Result<Self, ReductionError> {
        ReductionEngine::check_leg_count(legs.len())?;
        let cycles = CpuReductionTables::check(&tables)?;
        let engine = ReductionEngine::new(tables.len(), cycles, legs)?;
        let tables = CpuReductionTables::new(tables, engine.rounds, engine.legs.len())?;
        Ok(Self { engine, tables })
    }

    /// Returns one scalar per original table after the successful final bind.
    /// The CPU evaluator has already released its dense tables.
    pub fn final_values(&self) -> Result<&[F128], ReductionError> {
        self.engine.final_values()
    }

    /// Before any round, diagnose the first leg whose supplied claim disagrees
    /// with its defining equality sum. This optional scan is outside proving.
    pub fn check_claims(&self) -> Result<(), ReductionError> {
        if !matches!(self.engine.state, State::Round(0)) {
            return Err(ReductionError::Unfinished);
        }
        for (leg, value) in self.engine.legs.iter().enumerate() {
            let mut sum = F128Accumulator::default();
            for (&eq, &g) in eq_table(&value.point, None)
                .iter()
                .zip(self.tables.table(value.table))
            {
                sum.fmadd(eq, g);
            }
            let actual = sum.reduce();
            if actual != value.claim {
                return Err(ReductionError::Claim {
                    leg,
                    expected: value.claim,
                    actual,
                });
            }
        }
        Ok(())
    }
}

impl ProveRounds<F128> for ReductionCore {
    fn num_rounds(&self) -> usize {
        self.engine.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.engine
            .prove_round(bind, round, previous_claim, |request| {
                self.tables.round(request)
            })
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.engine.finish_rounds(bind, |request| {
            Ok::<_, ReductionError>((self.tables.finish(request), ()))
        })
    }
}

// keep: (c) multi-chunk folds must preserve the equality-weighted terminal claim.
#[test]
#[expect(clippy::unwrap_used, reason = "valid low-first reduction fixture")]
fn strided_folds_preserve_cycle_order() {
    let point: Vec<_> = (3..17).map(F128::from_raw).collect();
    let binds: Vec<_> = (47..61).map(F128::from_raw).collect();
    let table: Vec<_> = (0..1_u128 << point.len())
        .map(|i| F128::from_raw(i.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(i as u32)))
        .collect();
    let eval = |point: &[F128]| -> F128 {
        eq_table(point, None)
            .into_iter()
            .zip(&table)
            .map(|(w, &v)| w * v)
            .sum()
    };
    let mut claim = eval(&point);
    let expected = eval(&binds);
    let scale: F128 = point
        .iter()
        .zip(&binds)
        .map(|(&p, &r)| F128::from_raw(1) + p + r)
        .product();
    let leg = ReductionLeg {
        table: 0,
        point,
        coefficient: F128::from_raw(1),
        claim,
    };
    let mut core = ReductionCore::new(vec![table], vec![leg]).unwrap();
    let mut previous = None;
    for (round, &bind) in binds.iter().enumerate() {
        claim = core
            .prove_round(previous, round, claim)
            .unwrap()
            .evaluate(bind);
        previous = Some(bind);
    }
    core.finish_rounds(previous.unwrap()).unwrap();
    assert_eq!(core.final_values().unwrap(), [expected]);
    assert_eq!(claim, scale * expected);
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "test fixtures fail by panicking")]
mod tests {
    use super::{ReductionCore, ReductionLeg};
    use crate::oracle::{mle_at, round_polynomial};
    use crate::synth::{SynthProfile, SyntheticTrace};
    use jolt_field::{Field, F128};
    use jolt_sumcheck::ProveRounds;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn eq(point: &[F128], vertex: usize) -> F128 {
        point
            .iter()
            .enumerate()
            .map(|(i, &t)| F128::from_raw(1) + t + F128::from_raw(((vertex >> i) & 1) as u128))
            .product()
    }

    fn quotient(table: &[F128], bound: &[F128], suffix: &[F128]) -> F128 {
        (0..1 << suffix.len())
            .map(|vertex| {
                let point: Vec<_> = bound
                    .iter()
                    .copied()
                    .chain((0..suffix.len()).map(|i| F128::from_raw(((vertex >> i) & 1) as u128)))
                    .collect();
                eq(suffix, vertex) * mle_at(table, &point).unwrap()
            })
            .sum()
    }

    #[test]
    fn reduction_without_legs_still_binds_every_table() {
        let zero = F128::from_raw(0);
        let challenges = [3, 5, 7].map(F128::from_raw);
        let tables = [11, 19].map(|offset| {
            (0..8)
                .map(|row| F128::from_raw(offset + row * row))
                .collect::<Vec<_>>()
        });
        let expected = tables
            .iter()
            .map(|table| mle_at(table, &challenges).unwrap())
            .collect::<Vec<_>>();
        let mut core = ReductionCore::new(Vec::from(tables), Vec::new()).unwrap();
        for round in 0..challenges.len() {
            let previous = round.checked_sub(1).map(|round| challenges[round]);
            let message = core.prove_round(previous, round, zero).unwrap();
            assert!(message.coefficients().iter().all(|&value| value == zero));
        }
        core.finish_rounds(challenges[2]).unwrap();
        assert_eq!(core.final_values().unwrap(), expected);
    }

    #[test]
    fn zero_scalar_preserves_nonzero_quotient_and_shared_table_binding() {
        let rounds = 4;
        let mut rng = ChaCha20Rng::seed_from_u64(7619);
        let trace = SyntheticTrace::new(SynthProfile::Local, rounds, 4, 98).unwrap();
        let weights: Vec<_> = (0..64).map(|_| F128::random(&mut rng)).collect();
        let table: Vec<_> = trace
            .rows()
            .iter()
            .map(|row| {
                weights
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| row[0] & (1 << bit) != 0)
                    .fold(F128::from_raw(0), |sum, (_, &w)| sum + w)
            })
            .collect();
        let points = [
            vec![
                F128::from_raw(0),
                F128::from_raw(1),
                F128::from_raw(91),
                F128::from_raw(117),
            ],
            vec![
                F128::from_raw(43),
                F128::from_raw(67),
                F128::from_raw(109),
                F128::from_raw(139),
            ],
        ];
        let challenges = [
            F128::from_raw(1),
            F128::from_raw(151),
            F128::from_raw(173),
            F128::from_raw(191),
        ];
        for count in [1, 2] {
            let legs: Vec<_> = points[..count]
                .iter()
                .enumerate()
                .map(|(i, point)| ReductionLeg {
                    table: 0,
                    point: point.clone(),
                    coefficient: F128::from_raw(37 + i as u128),
                    claim: quotient(&table, &[], point),
                })
                .collect();
            let eq_tables: Vec<Vec<_>> = points[..count]
                .iter()
                .map(|t| (0..table.len()).map(|j| eq(t, j)).collect())
                .collect();
            let leaves: Vec<_> = std::iter::once(table.as_slice())
                .chain(eq_tables.iter().map(Vec::as_slice))
                .collect();
            let mut claim: F128 = legs.iter().map(|leg| leg.coefficient * leg.claim).sum();
            let mut core = ReductionCore::new(vec![table.clone()], legs.clone()).unwrap();
            for round in 0..rounds {
                let message = core
                    .prove_round(
                        if round == 0 {
                            None
                        } else {
                            Some(challenges[round - 1])
                        },
                        round,
                        claim,
                    )
                    .unwrap();
                let expected = round_polynomial(&leaves, &challenges[..round], 2, |v| {
                    legs.iter()
                        .enumerate()
                        .map(|(i, leg)| leg.coefficient * v[0] * v[i + 1])
                        .sum()
                })
                .unwrap();
                assert_eq!(message, expected);
                for (i, leg) in core.engine.legs.iter().enumerate() {
                    assert_eq!(
                        leg.quotient,
                        quotient(&table, &challenges[..round], &points[i][round..])
                    );
                    let expected = quotient(&table, &challenges[..=round], &points[i][round + 1..]);
                    assert_eq!(leg.q[0] + challenges[round] * leg.q[1], expected);
                    if i == 0 {
                        assert_ne!(expected, F128::from_raw(0));
                    }
                    if round > 0 {
                        assert_eq!(leg.eq.current_scalar() == F128::from_raw(0), i == 0);
                    }
                }
                claim = message.evaluate(challenges[round]);
            }
            core.finish_rounds(challenges[rounds - 1]).unwrap();
            assert_eq!(
                core.final_values().unwrap(),
                [mle_at(&table, &challenges).unwrap()]
            );
        }
    }
}
