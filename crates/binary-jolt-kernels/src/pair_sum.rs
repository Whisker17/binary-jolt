//! Low-variable-first sum-check of a sum of dense table products.

use crate::error::BinaryJoltKernelError;
use crate::par::{CycleChunks, ParError};
use crate::round::outer::MemberId;
use crate::round::pairs::{bind_in_place_and_sum, sums};
use crate::round::sealed::Sealed;
use crate::round::{
    CallAuthority, ConstructCall, Member, RoundBackend, RoundCall, RoundEngine, RoundError,
    RoundScopeError, Step, TerminalCall,
};
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::prelude::*;
use std::error::Error as StdError;
use thiserror::Error;

mod bytecode;
pub use bytecode::BytecodePairs;

/// Invalid pair count, dense table geometry or request/storage match.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PairSumError {
    #[error("pair count {count} is outside 1..=8")]
    Pairs { count: usize },
    #[error("pair request does not match its storage")]
    Request,
    #[error("pair {pair} table {table} has length {actual}; it must match common length {expected} and be a power of two >= 2")]
    Length {
        pair: usize,
        table: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("bytecode pair count {count} is neither the four native pairs nor those and the two capture pairs")]
    BytecodePairs { count: usize },
}

/// Failure while constructing or settling a backend pair member.
#[derive(Debug, Error)]
pub enum PairBackendError {
    #[error("pair dimension {rounds} must be positive and below {limit}")]
    Dimension { rounds: usize, limit: usize },
    #[error("membership index {index} is outside the pair domain of length {length}")]
    Selector { index: usize, length: usize },
    #[error(transparent)]
    Round(#[from] RoundError),
    #[error(transparent)]
    Backend(Box<dyn StdError + Send + Sync>),
    #[error("{original}; cleanup failed: {cleanup}")]
    Cleanup {
        original: Box<PairBackendError>,
        cleanup: Box<dyn StdError + Send + Sync>,
    },
}

impl<E: StdError + Send + Sync + 'static> RoundScopeError<E> for PairBackendError {
    fn refusal_cause(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Backend(cause) => Some(cause.as_ref()),
            _ => None,
        }
    }

    fn with_cleanup(self, cleanup: E) -> Self {
        Self::Cleanup {
            original: Box::new(self),
            cleanup: Box::new(cleanup),
        }
    }

    fn teardown(cause: E) -> Self {
        Self::Backend(Box::new(cause))
    }
}

/// The native sums before host coefficient recovery. Round zero must include
/// `at_one`, so the initial claim is checked against both table endpoints.
pub struct PairSums {
    pub constant: F128,
    pub leading: F128,
    pub at_one: Option<F128>,
}

/// Native factor evaluations, independent of the caller's batching coefficient.
#[derive(Clone, Copy, Debug)]
pub struct PairTerminal {
    values: [(F128, F128); 8],
    count: usize,
}

impl PairTerminal {
    pub fn single(h: F128, r: F128) -> Self {
        let mut values = [(F128::from_raw(0), F128::from_raw(0)); 8];
        values[0] = (h, r);
        Self { values, count: 1 }
    }

    pub fn bytecode(pairs: [(F128, F128); 4]) -> Self {
        Self::native(&pairs)
    }

    /// The four bytecode pairs and the two zicclsm capture pairs, in order.
    pub fn bytecode_capture(pairs: [(F128, F128); 6]) -> Self {
        Self::native(&pairs)
    }

    /// One to eight native pairs, in input order; callers bound the count.
    fn native(pairs: &[(F128, F128)]) -> Self {
        let mut values = [(F128::from_raw(0), F128::from_raw(0)); 8];
        let count = pairs.len().min(values.len());
        values[..count].copy_from_slice(&pairs[..count]);
        Self { values, count }
    }

    pub fn values(&self) -> &[(F128, F128)] {
        &self.values[..self.count]
    }
}

/// The single nonzero entry of a bytecode membership selector. Construction
/// rejects an index outside the common pair domain, even when the factor is zero.
#[derive(Clone, Copy)]
pub struct PairSelector {
    pub index: usize,
    pub factor: F128,
}

impl PairSelector {
    fn bind(&mut self, challenge: F128) {
        self.factor *= if self.index & 1 == 0 {
            F128::from_raw(1) + challenge
        } else {
            challenge
        };
        self.index >>= 1;
    }

    fn pair(self) -> MembershipPair {
        let mut endpoints = [F128::from_raw(0); 2];
        endpoints[self.index & 1] = self.factor;
        MembershipPair {
            index: self.index & !1,
            endpoints,
        }
    }
}

/// An adjacent-pair index in the already-bound Valid table and the sparse
/// selector's two numeric endpoints. Add its product to the dense pair sums;
/// it is not a fifth native terminal pair.
#[derive(Clone, Copy)]
pub struct MembershipPair {
    index: usize,
    endpoints: [F128; 2],
}

impl MembershipPair {
    pub fn index(self) -> usize {
        self.index
    }

    pub fn endpoints(self) -> [F128; 2] {
        self.endpoints
    }
}

#[derive(Clone, Copy)]
enum PairShape {
    Image,
    Bytecode {
        selector: PairSelector,
        pairs: usize,
    },
}

impl PairShape {
    fn pair_count(self) -> usize {
        match self {
            Self::Image => 1,
            Self::Bytecode { pairs, .. } => pairs,
        }
    }

    fn membership(&mut self, bind: Option<F128>) -> Option<MembershipPair> {
        match self {
            Self::Image => None,
            Self::Bytecode { selector, .. } => {
                if let Some(challenge) = bind {
                    selector.bind(challenge);
                }
                Some(selector.pair())
            }
        }
    }
}

/// A construction request issued once by the round engine. The backend binds
/// the returned storage to `member` before accepting any subsequent request.
pub struct PairConstructPlan<'a> {
    authority: CallAuthority<'a, ConstructCall>,
    rounds: usize,
    pair_count: usize,
}

impl PairConstructPlan<'_> {
    pub fn member(&self) -> MemberId {
        self.authority.member()
    }
    pub fn rounds(&self) -> usize {
        self.rounds
    }
    pub fn length(&self) -> usize {
        1 << self.rounds
    }
    pub fn pair_count(&self) -> usize {
        self.pair_count
    }
}

#[derive(Clone, Copy)]
struct PairNumerics {
    round: usize,
    bind: Option<F128>,
    chunks: CycleChunks,
    pair_count: usize,
}

impl PairNumerics {
    fn new(
        rounds: usize,
        round: usize,
        bind: Option<F128>,
        pair_count: usize,
    ) -> Result<Self, ParError> {
        Ok(Self {
            round,
            bind,
            chunks: CycleChunks::new(rounds, round)?,
            pair_count,
        })
    }

    fn message(
        &self,
        sums: PairSums,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if self.round == 0 {
            let at_one = sums.at_one.ok_or(SumcheckError::MissingEvaluationSource {
                kind: "pair sum initial endpoint",
            })?;
            let actual = sums.constant + at_one;
            if actual != claim {
                return Err(SumcheckError::RoundCheckFailed {
                    round: 0,
                    expected: claim,
                    actual,
                });
            }
        }
        Ok(UnivariatePoly::new(vec![
            sums.constant,
            claim + sums.leading,
            sums.leading,
        ]))
    }
}

/// The engine's one round request: bind the previous challenge if present,
/// then sum adjacent low-first pairs over exactly `active_len` entries.
pub struct PairRoundPlan<'a> {
    authority: CallAuthority<'a, RoundCall>,
    numerics: PairNumerics,
    membership: Option<MembershipPair>,
}

impl PairRoundPlan<'_> {
    pub fn member(&self) -> MemberId {
        self.authority.member()
    }
    pub fn round(&self) -> usize {
        self.numerics.round
    }
    pub fn bind(&self) -> Option<F128> {
        self.numerics.bind
    }
    pub fn active_len(&self) -> usize {
        self.numerics.chunks.len()
    }
    pub fn pair_count(&self) -> usize {
        self.numerics.pair_count
    }
    pub fn membership(&self) -> Option<MembershipPair> {
        self.membership
    }
    pub fn at_one(&self) -> bool {
        self.round() == 0
    }
}

/// Final low-first bind of the last two entries of every native factor.
pub struct PairTerminalPlan<'a> {
    authority: CallAuthority<'a, TerminalCall>,
    challenge: F128,
    pair_count: usize,
}

impl PairTerminalPlan<'_> {
    pub fn member(&self) -> MemberId {
        self.authority.member()
    }
    pub fn challenge(&self) -> F128 {
        self.challenge
    }
    pub fn pair_count(&self) -> usize {
        self.pair_count
    }
    pub fn active_len(&self) -> usize {
        2
    }
}

/// Pair storage and arithmetic under the engine's per-call backend scope.
/// Implementations must reject a foreign member or a request outside that scope.
pub trait PairBackend: RoundBackend {
    type Storage;

    fn round(
        context: &Self::Context,
        storage: &mut Self::Storage,
        plan: PairRoundPlan<'_>,
    ) -> Result<PairSums, Self::Error>;
    fn terminal(
        context: &Self::Context,
        storage: &mut Self::Storage,
        plan: PairTerminalPlan<'_>,
    ) -> Result<PairTerminal, Self::Error>;
}

struct PairMember<B: PairBackend> {
    storage: Option<B::Storage>,
    rounds: usize,
    shape: PairShape,
}

impl<B: PairBackend> Sealed for PairMember<B> {}

impl<B: PairBackend> Member for PairMember<B> {
    type Backend = B;
    type Terminal = PairTerminal;

    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn round(
        &mut self,
        context: &B::Context,
        authority: CallAuthority<'_, RoundCall>,
        step: Step,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let round = step.round();
        let bind = match step {
            Step::Start => None,
            Step::Bind { challenge, .. } => Some(challenge),
        };
        let numerics = PairNumerics::new(self.rounds, round, bind, self.shape.pair_count())
            .map_err(BinaryJoltKernelError::from)?;
        let storage = self
            .storage
            .as_mut()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "pair sum storage",
            })?;
        let sums = B::round(
            context,
            storage,
            PairRoundPlan {
                authority,
                numerics,
                membership: self.shape.membership(bind),
            },
        )
        .map_err(SumcheckError::backend)?;
        numerics.message(sums, claim)
    }

    fn finish(
        &mut self,
        context: &B::Context,
        authority: CallAuthority<'_, TerminalCall>,
        challenge: F128,
    ) -> Result<PairTerminal, SumcheckError<F128>> {
        let storage = self
            .storage
            .as_mut()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "pair sum storage",
            })?;
        let terminal = B::terminal(
            context,
            storage,
            PairTerminalPlan {
                authority,
                challenge,
                pair_count: self.shape.pair_count(),
            },
        )
        .map_err(SumcheckError::backend)?;
        self.storage = None;
        Ok(terminal)
    }

    fn retire(&mut self) {
        self.storage = None;
    }
}

/// Fail-closed engine for one image pair or four bytecode pairs with sparse
/// membership. [`PairSumCore`] also supports general CPU sums of up to eight pairs.
pub struct PairEngine<B: PairBackend> {
    inner: RoundEngine<PairMember<B>>,
}

impl<B: PairBackend> PairEngine<B> {
    /// Adopts already prepared backend storage inside the construction scope.
    /// The closure must bind that storage to the issued member identity.
    pub fn image(
        context: B::Context,
        rounds: usize,
        build: impl FnOnce(&B::Context, PairConstructPlan<'_>) -> Result<B::Storage, B::Error>,
    ) -> Result<Self, PairBackendError> {
        Self::construct(context, rounds, PairShape::Image, build)
    }

    /// Constructs four native pairs and a sparse membership product. The backend
    /// folds Valid alongside its pairs and includes membership in the same sums.
    pub fn bytecode(
        context: B::Context,
        rounds: usize,
        selector: PairSelector,
        build: impl FnOnce(&B::Context, PairConstructPlan<'_>) -> Result<B::Storage, B::Error>,
    ) -> Result<Self, PairBackendError> {
        Self::bytecode_pairs(context, rounds, 4, selector, build)
    }

    /// As [`Self::bytecode`] with `pairs` native pairs: the four, or under
    /// zicclsm those and the two capture pairs.
    pub fn bytecode_pairs(
        context: B::Context,
        rounds: usize,
        pairs: usize,
        selector: PairSelector,
        build: impl FnOnce(&B::Context, PairConstructPlan<'_>) -> Result<B::Storage, B::Error>,
    ) -> Result<Self, PairBackendError> {
        Self::construct(
            context,
            rounds,
            PairShape::Bytecode { selector, pairs },
            build,
        )
    }

    fn construct(
        context: B::Context,
        rounds: usize,
        shape: PairShape,
        build: impl FnOnce(&B::Context, PairConstructPlan<'_>) -> Result<B::Storage, B::Error>,
    ) -> Result<Self, PairBackendError> {
        let inner = RoundEngine::construct(context, |context, authority| {
            B::scope(context, || {
                let authority = authority?;
                if rounds == 0 || rounds >= usize::BITS as usize {
                    return Err(PairBackendError::Dimension {
                        rounds,
                        limit: usize::BITS as usize,
                    });
                }
                if let PairShape::Bytecode { selector, .. } = shape {
                    if selector.index >= 1 << rounds {
                        return Err(PairBackendError::Selector {
                            index: selector.index,
                            length: 1 << rounds,
                        });
                    }
                }
                let storage = build(
                    context,
                    PairConstructPlan {
                        authority,
                        rounds,
                        pair_count: shape.pair_count(),
                    },
                )
                .map_err(|error| PairBackendError::Backend(Box::new(error)))?;
                Ok(PairMember {
                    storage: Some(storage),
                    rounds,
                    shape,
                })
            })
        })?;
        Ok(Self { inner })
    }

    pub fn final_values(&self) -> Result<PairTerminal, RoundError> {
        self.inner.final_values()
    }
}

impl<B: PairBackend> ProveRounds<F128> for PairEngine<B> {
    fn num_rounds(&self) -> usize {
        self.inner.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.inner.prove_round(bind, round, previous_claim)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.inner.finish_rounds(bind)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Pair {
    h: Vec<F128>,
    r: Vec<F128>,
}

enum State {
    Round(usize),
    LastBind,
    Finished(Vec<(F128, F128)>),
}

impl Pair {
    fn prepare(
        pairs: Vec<(Vec<F128>, Vec<F128>)>,
        length: usize,
    ) -> Result<Vec<Self>, PairSumError> {
        for (pair, (h, r)) in pairs.iter().enumerate() {
            for (table, actual) in [("H", h.len()), ("R", r.len())] {
                if actual < 2 || !actual.is_power_of_two() || actual != length {
                    return Err(PairSumError::Length {
                        pair,
                        table,
                        expected: length,
                        actual,
                    });
                }
            }
        }
        Ok(pairs.into_iter().map(|(h, r)| Self { h, r }).collect())
    }

    fn reduce(pairs: &mut [Self], numerics: PairNumerics) -> Result<PairSums, PairSumError> {
        let chunks = numerics.chunks;
        let merge = crate::round::merge;
        let zero = || [F128Accumulator::default(); 3];
        let evaluate = |pair: &mut Self| pair.round_sums(numerics.bind, chunks.chunk_len());
        let sums = if chunks.len() > chunks.chunk_len() {
            pairs
                .par_iter_mut()
                .map(evaluate)
                .try_reduce(zero, |a, b| Ok(merge(a, b)))?
        } else {
            pairs
                .iter_mut()
                .map(evaluate)
                .try_fold(zero(), |a, b| b.map(|b| merge(a, b)))?
        };
        let [constant, leading, at_one] = sums.map(Accumulator::reduce);
        Ok(PairSums {
            constant,
            leading,
            at_one: (numerics.round == 0).then_some(at_one),
        })
    }

    fn round_sums(
        &mut self,
        bind: Option<F128>,
        chunk_len: usize,
    ) -> Result<[F128Accumulator; 3], PairSumError> {
        match bind {
            Some(challenge) => {
                bind_in_place_and_sum(&mut self.h, &mut self.r, challenge, 2 * chunk_len)
                    .map_err(|_| PairSumError::Request)
            }
            None => Ok(sums::<true>(&self.h, &self.r, chunk_len)),
        }
    }
}

/// Degree-two sum-check of `sum_t sum_k H_t[k] * R_t[k]`.
/// Round zero checks the supplied claim against both endpoints of the tables.
/// Later rounds recover the value at one from the preceding claim.
pub struct PairSumCore {
    pairs: Vec<Pair>,
    rounds: usize,
    state: State,
}

impl PairSumCore {
    /// Takes one to eight pairs of equally sized power-of-two tables of length at least two.
    pub fn new(pairs: Vec<(Vec<F128>, Vec<F128>)>) -> Result<Self, PairSumError> {
        if !(1..=8).contains(&pairs.len()) {
            return Err(PairSumError::Pairs { count: pairs.len() });
        }
        let length = pairs[0].0.len();
        Ok(Self {
            pairs: Pair::prepare(pairs, length)?,
            rounds: length.ilog2() as usize,
            state: State::Round(0),
        })
    }

    /// Returns each `(H(point), R(point))` in input order after `finish_rounds`;
    /// before completion, the slice is empty.
    pub fn final_values(&self) -> &[(F128, F128)] {
        match &self.state {
            State::Finished(values) => values,
            State::Round(_) | State::LastBind => &[],
        }
    }
}

impl ProveRounds<F128> for PairSumCore {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let expected = match self.state {
            State::Round(next) => next,
            State::LastBind | State::Finished(_) => self.rounds,
        };
        if round != expected || round >= self.rounds {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "pair sum previous challenge",
            });
        }
        // PairSumCore::new and the round checks above pin this geometry.
        let numerics = PairNumerics::new(self.rounds, round, bind, self.pairs.len())
            .map_err(BinaryJoltKernelError::from)?;
        let sums = Pair::reduce(&mut self.pairs, numerics).map_err(BinaryJoltKernelError::from)?;
        let message = numerics.message(sums, previous_claim)?;
        self.state = if round + 1 == self.rounds {
            State::LastBind
        } else {
            State::Round(round + 1)
        };
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if !matches!(self.state, State::LastBind) {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "pair sum final challenge",
            });
        }
        let values = self
            .pairs
            .iter()
            .map(|pair| {
                (
                    pair.h[0] + bind * (pair.h[0] + pair.h[1]),
                    pair.r[0] + bind * (pair.r[0] + pair.r[1]),
                )
            })
            .collect();
        drop(std::mem::take(&mut self.pairs));
        self.state = State::Finished(values);
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "assertions and fixture setup fail the test"
)]
mod tests {
    use super::*;
    use crate::residency::{CpuResidency, Residency};
    use std::convert::Infallible;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[derive(Default)]
    struct Observed {
        depth: AtomicUsize,
        scopes: AtomicUsize,
        calls: AtomicUsize,
        drops: AtomicUsize,
    }

    struct Storage {
        pair: Pair,
        member: MemberId,
        observed: Arc<Observed>,
    }

    impl Drop for Storage {
        fn drop(&mut self) {
            let _ = self.observed.drops.fetch_add(1, Ordering::Relaxed);
            assert_eq!(self.observed.depth.load(Ordering::Relaxed), 1);
        }
    }

    struct Backend;

    impl Residency for Backend {
        type Context = Arc<Observed>;
        type Error = Infallible;
        type Buffer<T: Send + Sync + 'static> = Vec<T>;

        fn from_host<T: Send + Sync + 'static>(
            _: &Self::Context,
            values: Vec<T>,
        ) -> Result<Vec<T>, Infallible> {
            CpuResidency::from_host(&(), values)
        }

        fn into_host<T: Send + Sync + 'static>(
            _: &Self::Context,
            values: Vec<T>,
        ) -> Result<Vec<T>, Infallible> {
            CpuResidency::into_host(&(), values)
        }

        fn len<T: Send + Sync + 'static>(values: &Vec<T>) -> usize {
            values.len()
        }
    }

    impl RoundBackend for Backend {
        type Field = Vec<F128>;

        fn scope<T, H: RoundScopeError<Infallible>>(
            context: &Self::Context,
            call: impl FnOnce() -> Result<T, H>,
        ) -> Result<T, H> {
            assert_eq!(context.depth.fetch_add(1, Ordering::Relaxed), 0);
            let _ = context.scopes.fetch_add(1, Ordering::Relaxed);
            let result = call();
            assert_eq!(context.depth.fetch_sub(1, Ordering::Relaxed), 1);
            result
        }
    }

    impl PairBackend for Backend {
        type Storage = Storage;

        fn round(
            context: &Self::Context,
            storage: &mut Storage,
            plan: PairRoundPlan<'_>,
        ) -> Result<PairSums, Infallible> {
            assert_eq!(context.depth.load(Ordering::Relaxed), 1);
            assert_eq!(storage.member, plan.member());
            assert_eq!(plan.pair_count(), 1);
            assert_eq!(
                storage.pair.h.len(),
                plan.active_len() * if plan.bind().is_some() { 2 } else { 1 }
            );
            let _ = context.calls.fetch_add(1, Ordering::Relaxed);
            let [constant, leading, at_one] = storage
                .pair
                .round_sums(plan.bind(), plan.active_len())
                .unwrap()
                .map(Accumulator::reduce);
            Ok(PairSums {
                constant,
                leading,
                at_one: plan.at_one().then_some(at_one),
            })
        }

        fn terminal(
            context: &Self::Context,
            storage: &mut Storage,
            plan: PairTerminalPlan<'_>,
        ) -> Result<PairTerminal, Infallible> {
            assert_eq!(context.depth.load(Ordering::Relaxed), 1);
            assert_eq!(storage.member, plan.member());
            assert_eq!(plan.active_len(), 2);
            assert_eq!(plan.pair_count(), 1);
            let _ = context.calls.fetch_add(1, Ordering::Relaxed);
            let pair = &storage.pair;
            let bind = plan.challenge();
            Ok(PairTerminal::single(
                pair.h[0] + bind * (pair.h[0] + pair.h[1]),
                pair.r[0] + bind * (pair.r[0] + pair.r[1]),
            ))
        }
    }

    fn engine(h: Vec<F128>, r: Vec<F128>) -> (Arc<Observed>, PairEngine<Backend>) {
        let observed = Arc::new(Observed::default());
        let result = PairEngine::<Backend>::image(
            observed.clone(),
            h.len().ilog2() as usize,
            |context, plan| {
                assert_eq!(context.depth.load(Ordering::Relaxed), 1);
                assert_eq!(plan.length(), h.len());
                assert_eq!(plan.rounds(), h.len().ilog2() as usize);
                assert_eq!(plan.pair_count(), 1);
                Ok(Storage {
                    pair: Pair { h, r },
                    member: plan.member(),
                    observed: context.clone(),
                })
            },
        )
        .unwrap();
        (observed, result)
    }

    #[cfg(feature = "test-utils")]
    #[test]
    fn pair_engine_messages_use_distinct_node_oracle_and_keep_zero_native_factors() {
        use crate::oracle::{mle_at, round_polynomial};

        for rounds in [1, 3, 7] {
            for zero_h in [false, true] {
                let h: Vec<_> = (0..1 << rounds)
                    .map(|i| F128::from_raw(if zero_h { 0 } else { (3 * i + 7) as u128 }))
                    .collect();
                let r: Vec<_> = (0..1 << rounds)
                    .map(|i| F128::from_raw((11 * i + 9) as u128))
                    .collect();
                let mut claim = h.iter().zip(&r).map(|(&h, &r)| h * r).sum();
                let (observed, mut engine) = engine(h.clone(), r.clone());
                let mut point = Vec::new();
                assert!(engine.final_values().is_err());
                for round in 0..rounds {
                    let expected =
                        round_polynomial(&[&h, &r], &point, 2, |values| values[0] * values[1])
                            .unwrap();
                    let message = engine
                        .prove_round(point.last().copied(), round, claim)
                        .unwrap();
                    assert_eq!(message, expected);
                    let challenge = match round {
                        0 => F128::from_raw(0),
                        1 => F128::from_raw(1),
                        _ => F128::from_raw(17 + round as u128),
                    };
                    claim = message.evaluate(challenge);
                    point.push(challenge);
                }
                engine.finish_rounds(*point.last().unwrap()).unwrap();
                assert_eq!(
                    engine.final_values().unwrap().values(),
                    [(mle_at(&h, &point).unwrap(), mle_at(&r, &point).unwrap())]
                );
                assert_eq!(observed.drops.load(Ordering::Relaxed), 1);
            }
        }
    }

    #[test]
    fn pair_engine_rejects_invalid_dimensions_inside_construction_scope() {
        for rounds in [0, usize::BITS as usize] {
            let observed = Arc::new(Observed::default());
            let result = PairEngine::<Backend>::image(observed.clone(), rounds, |_, _| {
                panic!("invalid geometry must not reach backend construction")
            });
            assert!(
                matches!(result, Err(PairBackendError::Dimension { rounds: actual, .. }) if actual == rounds)
            );
            assert_eq!(observed.scopes.load(Ordering::Relaxed), 1);
            assert_eq!(observed.depth.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn pair_engine_invalid_lifecycle_or_claim_retires_in_scope_and_fails_closed() {
        let one = F128::from_raw(1);
        for failure in 0..6 {
            let (observed, mut engine) = engine(vec![one; 4], vec![one; 4]);
            let error = match failure {
                0 => engine.prove_round(None, 1, one),
                1 => engine.prove_round(Some(one), 0, one),
                2 => engine.prove_round(None, 0, one),
                3 => {
                    let _ = engine.finish_rounds(one).unwrap_err();
                    engine.prove_round(None, 0, one)
                }
                4 => {
                    let _ = engine.prove_round(None, 0, F128::from_raw(0)).unwrap();
                    engine.prove_round(None, 1, F128::from_raw(0))
                }
                _ => {
                    let _ = engine.prove_round(None, 0, F128::from_raw(0)).unwrap();
                    engine.prove_round(None, 0, one)
                }
            };
            assert!(error.is_err());
            assert_eq!(observed.drops.load(Ordering::Relaxed), 1);
            let before = observed.calls.load(Ordering::Relaxed);
            let scopes = observed.scopes.load(Ordering::Relaxed);
            assert!(engine.prove_round(None, 0, one).is_err());
            assert!(engine.finish_rounds(one).is_err());
            assert!(engine.final_values().is_err());
            assert_eq!(observed.calls.load(Ordering::Relaxed), before);
            assert_eq!(observed.scopes.load(Ordering::Relaxed), scopes);
        }
    }
}
