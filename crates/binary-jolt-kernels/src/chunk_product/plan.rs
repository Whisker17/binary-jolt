use super::validation::check_address_points;
use super::{ChunkProductError, State};
use crate::round::eq::eq_table;
use crate::source::GroupPlan;
use binary_jolt_arith::MAX_CHUNKS;
use jolt_field::F128;
use jolt_sumcheck::SumcheckError;
use std::sync::atomic::{AtomicU64, Ordering};

/// Reply lanes of one equality term: `[q(0), leading coefficient, q(2), ..,
/// q(1)]`, the nodes `2..d` running up to `q(1)` at lane `max(d, 2)`, zero
/// beyond.
pub const TERM_LANES: usize = MAX_CHUNKS + 1;

/// One equality term's reply lanes for a round of an external evaluator.
pub type TermSums = [F128; TERM_LANES];

/// Binds an evaluator gathers from the compact digits before its chunk tables
/// are dense: the round binding the last of them reads the digits last and
/// materializes the tables.
pub const GATHERED_BINDS: usize = 4;

/// The identity of one [`ChunkRoundPlan`], which every request of its schedule
/// carries. Issued once per plan, and refused rather than wrapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkPlanId(u64);

static PLANS: AtomicU64 = AtomicU64::new(0);

impl ChunkPlanId {
    pub(super) fn issue() -> Result<Self, ChunkProductError> {
        PLANS
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |plans| {
                plans.checked_add(1)
            })
            .map(Self)
            .map_err(|_| ChunkProductError::PlansExhausted)
    }
}

/// One equality term's weights over its cycle point after the first
/// coordinate, split into an early table over the next `early` coordinates and
/// a late table over the rest. Entry `i` of a table over `k` coordinates is
/// their equality at the bit reversal of `i` in `k` bits, so the coordinate
/// bound next is the top index bit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TermWeights {
    pub early: Vec<F128>,
    pub late: Vec<F128>,
    suffix_point: Box<[F128]>,
}

impl TermWeights {
    /// Low-first coordinates after the initial split, without the term coefficient.
    pub fn suffix_point(&self) -> &[F128] {
        &self.suffix_point
    }
}

/// What an evaluator reads: the validated group it evaluates, each column's
/// equality table over its chunk point, indexed by digit, and each term's
/// split weights when terms-weighted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkRoundPlan {
    pub(super) id: ChunkPlanId,
    pub(super) group: GroupPlan,
    pub(super) tables: Vec<Vec<F128>>,
    pub(super) weight: ProductWeightPlan,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ProductWeightPlan {
    Dense,
    Terms(Vec<TermWeights>),
}

impl ChunkRoundPlan {
    /// Builds a terms-weighted plan over `group`'s columns and each term's
    /// cycle point, checking chunk widths, cycle count and point lengths.
    pub fn new_terms(
        group: &GroupPlan,
        points: Vec<Vec<F128>>,
        term_points: &[Vec<F128>],
    ) -> Result<Self, ChunkProductError> {
        let _ = check_address_points(group.widths(), &points)?;
        let cycles = group.cycles();
        if cycles < 2 || !cycles.is_power_of_two() {
            return Err(ChunkProductError::Cycles { cycles });
        }
        let log_t = cycles.trailing_zeros() as usize;
        if let Some((term, point)) = term_points
            .iter()
            .enumerate()
            .find(|(_, point)| point.len() != log_t)
        {
            return Err(ChunkProductError::TermPoint {
                term,
                expected: log_t,
                actual: point.len(),
            });
        }
        let id = ChunkPlanId::issue()?;
        let early = (log_t - 1) / 2;
        let weights = term_points
            .iter()
            .map(|point| TermWeights {
                early: reversed_table(&point[1..=early]),
                late: reversed_table(&point[1 + early..]),
                suffix_point: point[1..].into(),
            })
            .collect();
        Ok(Self {
            id,
            group: group.clone(),
            tables: points.iter().map(|point| eq_table(point, None)).collect(),
            weight: ProductWeightPlan::Terms(weights),
        })
    }

    /// Starts the compact-source round schedule for this plan.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn schedule(&self) -> ChunkSchedule {
        ChunkSchedule::new(self.id, self.rounds())
    }

    pub fn id(&self) -> ChunkPlanId {
        self.id
    }

    pub fn group(&self) -> &GroupPlan {
        &self.group
    }

    pub fn tables(&self) -> &[Vec<F128>] {
        &self.tables
    }

    /// Whether the reply carries one combined dense-weight product.
    pub fn is_dense(&self) -> bool {
        matches!(self.weight, ProductWeightPlan::Dense)
    }

    pub fn terms(&self) -> &[TermWeights] {
        match &self.weight {
            ProductWeightPlan::Dense => &[],
            ProductWeightPlan::Terms(terms) => terms,
        }
    }

    /// One per cycle variable.
    pub fn rounds(&self) -> usize {
        self.group.cycles().trailing_zeros() as usize
    }

    /// Active reply lanes: one dense product or each equality term.
    pub fn lanes(&self) -> usize {
        match self.weight {
            ProductWeightPlan::Dense => self.tables.len() + 1,
            ProductWeightPlan::Terms(_) => term_reply_lanes(self.tables.len()),
        }
    }
}

/// How a request obtains each column's entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChunkPhase {
    /// Column `c`'s entry `j` after `log2(weights.len())` binds is
    /// `Σ_o weights[o] · tables[c][digit_c(j · weights.len() + o)]`;
    /// `materialize` keeps every entry the request reads as the dense tables
    /// after those binds.
    Gather {
        weights: Vec<F128>,
        materialize: bool,
    },
    /// The dense tables after `bound` binds, bound by the request's bind.
    Dense { bound: usize },
}

/// Which of each term's [`TermWeights`] a round halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightTable {
    Early,
    Late,
}

/// The round its schedule admitted, for its evaluator: bind the previous round's
/// tables by [`Self::bind`], halve each term's [`Self::halve`] table by its top
/// index bit, then sum [`Self::pairs`] pairs of the entries [`Self::phase`]
/// names, pair `p` weighing each term by its early entry at the bit reversal
/// of `p mod 2^e` in `e` bits times its late entry at the bit reversal of
/// `p >> e` in `l` bits, with `(e, l) = `[`Self::weight_bits`].
#[derive(Debug, PartialEq, Eq)]
pub struct ChunkRound {
    plan: ChunkPlanId,
    round: usize,
    bind: Option<F128>,
    pairs: usize,
    phase: ChunkPhase,
    halve: Option<WeightTable>,
    weight_bits: (usize, usize),
    last_read: bool,
    singular_endpoints: usize,
}

impl ChunkRound {
    pub fn plan(&self) -> ChunkPlanId {
        self.plan
    }

    pub fn round(&self) -> usize {
        self.round
    }

    /// The previous round's challenge, from the second round on.
    pub fn bind(&self) -> Option<F128> {
        self.bind
    }

    pub fn pairs(&self) -> usize {
        self.pairs
    }

    pub fn phase(&self) -> &ChunkPhase {
        &self.phase
    }

    pub fn halve(&self) -> Option<WeightTable> {
        self.halve
    }

    /// The early and late weight tables' coordinates after the halving.
    pub fn weight_bits(&self) -> (usize, usize) {
        self.weight_bits
    }

    /// Mask for the first `usize::BITS` terms that need an explicit q(1).
    pub fn singular_endpoints(&self) -> usize {
        self.singular_endpoints
    }

    /// Whether no later request reads the compact digits.
    pub fn last_read(&self) -> bool {
        self.last_read
    }
}

/// The finish its schedule admitted, for its evaluator: every column's entry
/// zero of [`Self::phase`] after binding the last challenge [`Self::bind`].
#[derive(Debug, PartialEq, Eq)]
pub struct ChunkFinish {
    plan: ChunkPlanId,
    bind: F128,
    phase: ChunkPhase,
}

impl ChunkFinish {
    pub fn plan(&self) -> ChunkPlanId {
        self.plan
    }

    pub fn bind(&self) -> F128 {
        self.bind
    }

    pub fn phase(&self) -> &ChunkPhase {
        &self.phase
    }
}

pub fn term_reply_lanes(d: usize) -> usize {
    d.max(2) + 1
}

/// The coordinates of `point` low-first in an equality table whose top index
/// bit is the first.
fn reversed_table(point: &[F128]) -> Vec<F128> {
    eq_table(&point.iter().rev().copied().collect::<Vec<_>>(), None)
}

/// Compact-source round and finish request generator for one [`ChunkRoundPlan`].
pub struct ChunkSchedule {
    pub(super) plan: ChunkPlanId,
    pub(super) log_t: usize,
    pub(super) gathered: Vec<F128>,
    pub(super) state: State,
}

impl ChunkSchedule {
    pub(super) fn new(plan: ChunkPlanId, log_t: usize) -> Self {
        Self {
            plan,
            log_t,
            gathered: Vec::with_capacity(GATHERED_BINDS),
            state: State::Round(0),
        }
    }

    fn phase(&self, binds: usize, materialize: bool) -> ChunkPhase {
        if binds <= GATHERED_BINDS {
            ChunkPhase::Gather {
                weights: eq_table(&self.gathered, None),
                materialize,
            }
        } else {
            ChunkPhase::Dense { bound: binds - 1 }
        }
    }

    pub(super) fn round(
        &mut self,
        round: usize,
        bind: Option<F128>,
    ) -> Result<ChunkRound, SumcheckError<F128>> {
        self.state.begin_round(self.log_t, bind, round)?;
        if let Some(r) = bind.filter(|_| self.gathered.len() < GATHERED_BINDS) {
            self.gathered.push(r);
        }
        let early = (self.log_t - 1) / 2;
        let late = self.log_t - 1 - early;
        let (halve, weight_bits) = match round {
            0 => (None, (early, late)),
            r if r <= early => (Some(WeightTable::Early), (early - r, late)),
            r => (Some(WeightTable::Late), (0, late - (r - early))),
        };
        Ok(ChunkRound {
            plan: self.plan,
            round,
            bind,
            pairs: 1 << (self.log_t - 1 - round),
            phase: self.phase(round, round == GATHERED_BINDS),
            halve,
            weight_bits,
            last_read: round == GATHERED_BINDS,
            singular_endpoints: 0,
        })
    }

    pub(super) fn finish(&mut self, bind: F128) -> Result<ChunkFinish, SumcheckError<F128>> {
        self.state.begin_finish()?;
        if self.gathered.len() < GATHERED_BINDS {
            self.gathered.push(bind);
        }
        Ok(ChunkFinish {
            plan: self.plan,
            bind,
            phase: self.phase(self.log_t, false),
        })
    }

    /// Issues round `round`'s request with `singular_endpoints` and advances the schedule.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn next_round(
        &mut self,
        round: usize,
        bind: Option<F128>,
        singular_endpoints: usize,
    ) -> Result<ChunkRound, SumcheckError<F128>> {
        let mut request = self.round(round, bind)?;
        request.singular_endpoints = singular_endpoints;
        self.state.complete_round(self.log_t, round);
        Ok(request)
    }

    /// Issues the finish request for `bind`.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn finish_request(&mut self, bind: F128) -> Result<ChunkFinish, SumcheckError<F128>> {
        self.finish(bind)
    }
}
