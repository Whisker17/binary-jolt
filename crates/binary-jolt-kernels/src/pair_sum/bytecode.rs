//! Host storage for the bytecode pairs and their sparse membership product.

use super::{
    Pair, PairBackend, PairBackendError, PairEngine, PairRoundPlan, PairSelector, PairSumError,
    PairSums, PairTerminal, PairTerminalPlan,
};
use crate::residency::{CpuResidency, Residency};
use crate::round::outer::MemberId;
use crate::round::{fold_adjacent, RoundBackend, RoundError, RoundScopeError};
#[cfg(feature = "allocative")]
use allocative::{Allocative, Visitor};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};

/// Four native dense products, and under zicclsm the two capture products, plus
/// `selector * Valid`, using the same numerical requests and fail-closed round
/// lifecycle as pair sums held by the backend.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct BytecodePairs {
    #[cfg_attr(feature = "allocative", allocative(visit = Self::visit_engine))]
    engine: PairEngine<Host>,
}

impl BytecodePairs {
    #[cfg(feature = "allocative")]
    fn visit_engine(engine: &PairEngine<Host>, visitor: &mut Visitor<'_>) {
        engine.inner.member().storage.visit(visitor);
    }

    /// Takes four or six pairs. Every table, Valid included, must share a
    /// power-of-two length >= 2. The selector index is checked even when its
    /// factor is zero. Native terminals exclude membership.
    pub fn new(
        pairs: Vec<(Vec<F128>, Vec<F128>)>,
        valid: Vec<F128>,
        selector: PairSelector,
    ) -> Result<Self, PairBackendError> {
        let count = pairs.len();
        if count != 4 && count != 6 {
            return Err(PairBackendError::Backend(Box::new(
                PairSumError::BytecodePairs { count },
            )));
        }
        let length = valid.len();
        if length < 2 || !length.is_power_of_two() {
            return Err(PairBackendError::Backend(Box::new(PairSumError::Length {
                pair: count,
                table: "Valid",
                expected: pairs.first().map_or(0, |(h, _)| h.len()),
                actual: length,
            })));
        }
        let engine = PairEngine::bytecode_pairs(
            (),
            length.ilog2() as usize,
            count,
            selector,
            |(), plan| {
                let pairs = Pair::prepare(pairs, plan.length())?;
                Ok(Storage {
                    member: plan.member(),
                    pairs,
                    valid,
                })
            },
        )?;
        Ok(Self { engine })
    }

    pub fn final_values(&self) -> Result<PairTerminal, RoundError> {
        self.engine.final_values()
    }
}

impl ProveRounds<F128> for BytecodePairs {
    fn num_rounds(&self) -> usize {
        self.engine.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.engine.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.engine.finish_rounds(bind)
    }
}

struct Host;

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct Storage {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    member: MemberId,
    pairs: Vec<Pair>,
    valid: Vec<F128>,
}

impl Storage {
    fn check(
        &self,
        member: MemberId,
        pair_count: usize,
        length: usize,
    ) -> Result<(), PairSumError> {
        if self.member != member
            || self.pairs.len() != pair_count
            || self.valid.len() != length
            || self
                .pairs
                .iter()
                .any(|pair| pair.h.len() != length || pair.r.len() != length)
        {
            return Err(PairSumError::Request);
        }
        Ok(())
    }
}

impl Residency for Host {
    type Context = ();
    type Error = PairSumError;
    type Buffer<T: Send + Sync + 'static> = Vec<T>;

    fn from_host<T: Send + Sync + 'static>(
        (): &(),
        values: Vec<T>,
    ) -> Result<Vec<T>, PairSumError> {
        let Ok(values) = CpuResidency::from_host(&(), values);
        Ok(values)
    }

    fn into_host<T: Send + Sync + 'static>(
        (): &(),
        values: Vec<T>,
    ) -> Result<Vec<T>, PairSumError> {
        let Ok(values) = CpuResidency::into_host(&(), values);
        Ok(values)
    }

    fn len<T: Send + Sync + 'static>(buffer: &Vec<T>) -> usize {
        buffer.len()
    }
}

impl RoundBackend for Host {
    type Field = Vec<F128>;

    fn scope<T, H: RoundScopeError<PairSumError>>(
        (): &(),
        call: impl FnOnce() -> Result<T, H>,
    ) -> Result<T, H> {
        call()
    }
}

impl PairBackend for Host {
    type Storage = Storage;

    fn round(
        (): &(),
        storage: &mut Storage,
        plan: PairRoundPlan<'_>,
    ) -> Result<PairSums, PairSumError> {
        storage.check(
            plan.member(),
            plan.pair_count(),
            plan.active_len() * if plan.bind().is_some() { 2 } else { 1 },
        )?;
        let membership = plan.membership().ok_or(PairSumError::Request)?;
        if membership.index() >= plan.active_len() {
            return Err(PairSumError::Request);
        }
        if let Some(challenge) = plan.bind() {
            fold_adjacent(&mut storage.valid, challenge).map_err(|_| PairSumError::Request)?;
        }
        let mut sums = Pair::reduce(&mut storage.pairs, plan.numerics)?;
        let [s0, s1] = membership.endpoints();
        let v = &storage.valid[membership.index()..membership.index() + 2];
        sums.constant += s0 * v[0];
        sums.leading += (s0 + s1) * (v[0] + v[1]);
        if let Some(at_one) = &mut sums.at_one {
            *at_one += s1 * v[1];
        }
        Ok(sums)
    }

    fn terminal(
        (): &(),
        storage: &mut Storage,
        plan: PairTerminalPlan<'_>,
    ) -> Result<PairTerminal, PairSumError> {
        storage.check(plan.member(), plan.pair_count(), plan.active_len())?;
        let bind = plan.challenge();
        let values = storage
            .pairs
            .iter()
            .map(|pair| {
                (
                    pair.h[0] + bind * (pair.h[0] + pair.h[1]),
                    pair.r[0] + bind * (pair.r[0] + pair.r[1]),
                )
            })
            .collect::<Vec<_>>();
        Ok(PairTerminal::native(&values))
    }
}
