//! P5 level schedule: closed-form level costs, the Pareto tails and the
//! P5 objective under the work, grind and auxiliary-symbol caps.

use binary_jolt_arith::integer::RecordLayout;
use binary_jolt_transcript::LANE_RATE_BYTES;
use serde::{Deserialize, Serialize};

use crate::bitz::exponent::batch::BatchGeometry;
use crate::bitz::exponent::claims::{
    planned_equation_count, planned_row_scalings, schedule_equation_count,
};
use crate::bitz::leaves::combination_transcript_bytes;

use super::arith::Ratio;
use super::aux::{choose_rate, AuxRoot, ExpectedBytes, RateChoice};
use super::geometry::{
    max_levels, AuxTables, Level, Levels, P1_LOG_N_LIMIT, PARTIAL_ROW_LOG, R_LOG_LIMIT,
};
use super::late::Placement;
use super::prime::{FqSites, PrimeSource};
use super::sampler::{expected_charge, expected_charge_for_interval};
use super::tables::INTERVAL_EIGHTHS;
use super::version::{BitzVersion, Pricing};
use super::PlanError;
use std::cell::RefCell;
use std::sync::OnceLock;

mod cut;
mod frontier;
mod generate;
pub(crate) use cut::BigintFrontier;
#[cfg(test)]
#[path = "tests_policy.rs"]
mod tests_policy;
#[cfg(feature = "fixture-generation")]
pub use generate::{render_frontier, vector_frontiers};

/// Bytes of one encoded H or Fq element.
const ELEMENT_BYTES: u64 = 16;
const TERMINAL_H_PRODUCTS_PER_COLUMN: u64 = 3;
/// Absorbed or squeezed bytes per Keccak permutation.
pub(super) const SPONGE_RATE: u64 = LANE_RATE_BYTES as u64;

/// Verifier operation counts of the work model.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    elements: u64,
    input_claims: u64,
    h: u64,
    fq: u64,
    exps: u64,
    rounds: u64,
}

impl Counts {
    /// Work scaled by `pricing.scale`.
    fn work(self, pricing: &Pricing) -> Result<u128, PlanError> {
        if let (Ok(h), Ok(fq), Ok(exp), Ok(perm)) = (
            u64::try_from(pricing.h),
            u64::try_from(pricing.fq),
            u64::try_from(pricing.exp),
            u64::try_from(pricing.perm),
        ) {
            if let Some(total) = h
                .checked_mul(self.h)
                .and_then(|a| a.checked_add(fq.checked_mul(self.fq)?))
                .and_then(|a| a.checked_add(exp.checked_mul(self.exps)?))
                .and_then(|a| a.checked_add(perm.checked_mul(self.rounds)?))
            {
                return Ok(u128::from(total));
            }
        }
        [
            (pricing.h, self.h),
            (pricing.fq, self.fq),
            (pricing.exp, self.exps),
            (pricing.perm, self.rounds),
        ]
        .iter()
        .try_fold(0u128, |acc, &(weight, count)| {
            weigh(weight, count)?
                .checked_add(acc)
                .ok_or(PlanError::Overflow)
        })
    }
}

/// `weight * count` for a scaled weight. Every product of a version weight or model constant
/// with a count goes through this or another checked operation; the unchecked arithmetic in
/// this module only combines the admitted level geometry and the level count.
fn weigh(weight: u128, count: u64) -> Result<u128, PlanError> {
    weight
        .checked_mul(u128::from(count))
        .ok_or(PlanError::Overflow)
}

/// `a + b`, or [`PlanError::Overflow`].
fn add(a: u64, b: u64) -> Result<u64, PlanError> {
    a.checked_add(b).ok_or(PlanError::Overflow)
}

enum TerminalColumnBound {
    Unbounded,
    NoColumns,
    MaxLog(u32),
}

impl TerminalColumnBound {
    fn from_budget(pricing: &Pricing, scaled_budget: u128) -> Result<Self, PlanError> {
        let column_work = weigh(pricing.h, TERMINAL_H_PRODUCTS_PER_COLUMN)?
            .checked_add(pricing.fq)
            .and_then(|work| work.checked_add(pricing.exp))
            .ok_or(PlanError::Overflow)?;
        Ok(Self::from_ratio(scaled_budget, column_work))
    }

    fn from_ratio(budget: u128, work: u128) -> Self {
        if work == 0 {
            return Self::Unbounded;
        }
        if budget < work {
            return Self::NoColumns;
        }
        // The trial product has the same bit width as the budget.
        let shift = budget.ilog2() - work.ilog2();
        Self::MaxLog(shift - u32::from((work << shift) > budget))
    }

    fn allows(&self, column_log: u8) -> bool {
        match *self {
            Self::Unbounded => true,
            Self::NoColumns => false,
            Self::MaxLog(max) => u32::from(column_log) <= max,
        }
    }
}

/// Per-level work outside the shared exponent forest.
fn counts(level: Level, first: bool) -> Counts {
    let rows = 1u64 << level.r();
    let mut c = Counts {
        h: 2 * rows + planned_row_scalings(level) + planned_equation_count(level),
        ..Counts::default()
    };
    if first {
        c.fq = rows;
        c.exps = rows + u64::from(!level.is_terminal());
    } else if level.r() >= PARTIAL_ROW_LOG {
        let seeds = rows >> PARTIAL_ROW_LOG;
        (c.fq, c.exps) = (seeds, seeds);
        c.h += 2 * (rows - seeds);
    }
    if level.is_terminal() {
        let columns = 1u64 << level.column_log();
        c.elements = columns;
        c.h += TERMINAL_H_PRODUCTS_PER_COLUMN * columns;
        c.fq += columns;
        c.exps += columns;
    } else {
        c.h += 2 * (1 << PARTIAL_ROW_LOG);
    }
    c
}

/// One GKR round permutation per parent coordinate and one input binding per
/// positive-dimensional layer. A zero-dimensional layer still checks its children.
fn batch_counts(
    max_r: u8,
    column_log: u8,
    levels: u8,
    version: &BitzVersion,
) -> Result<Counts, PlanError> {
    let batch = BatchGeometry::new(max_r, column_log, usize::from(levels));
    let layers = batch.layers().len() as u64;
    let rounds = batch.layers().map(|layer| layer.parent_vars() as u64).sum();
    let h = version.gkr_round_h[1]
        .checked_mul(rounds)
        .and_then(|round_work| {
            version.gkr_layer_h[1]
                .checked_mul(layers)?
                .checked_add(round_work)
        })
        .ok_or(PlanError::Overflow)?;
    Ok(Counts {
        elements: batch.sent_values(),
        input_claims: batch
            .layers()
            .filter(|layer| layer.parent_vars() != 0)
            .count() as u64,
        h,
        rounds,
        ..Counts::default()
    })
}

/// The row exponents of a schedule from a known first `n`, four bits per level with the first
/// level in the top bits. Each later
/// level's `n` is `n - r + 7` of the one before and only the last level is terminal, so for
/// schedules of one length from one `n` the integer order is the lexicographic order of their
/// level sequences.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Rows {
    len: u8,
    packed: u128,
}

const ROW_BITS: u32 = 4;
const TOP_SHIFT: u32 = u128::BITS - ROW_BITS;

pub(super) const fn schedule_geometry_supported(n: u8, r: u8) -> bool {
    n <= P1_LOG_N_LIMIT && max_levels(n) <= Rows::CAPACITY && r <= Rows::MAX_R && r <= R_LOG_LIMIT
}

impl Rows {
    const CAPACITY: usize = (u128::BITS / ROW_BITS) as usize;
    const MAX_R: u8 = (1 << ROW_BITS) - 1;
    #[cfg(test)]
    const EMPTY: Self = Self { len: 0, packed: 0 };

    #[cfg(test)]
    const fn append(self, r: u8) -> Self {
        let shift = TOP_SHIFT - ROW_BITS * self.len as u32;
        Self {
            len: self.len + 1,
            packed: self.packed | ((r as u128) << shift),
        }
    }

    /// The rows whose levels are `packed`'s. Every level has `r >= 1`, so the lowest
    /// nonzero four bits hold the last level.
    const fn from_packed(packed: u128) -> Self {
        Self {
            len: (u128::BITS - packed.trailing_zeros()).div_ceil(ROW_BITS) as u8,
            packed,
        }
    }

    fn single(r: u8) -> Self {
        Self {
            len: 1,
            packed: u128::from(r) << TOP_SHIFT,
        }
    }

    fn prepend(r: u8, tail: Self) -> Result<Self, PlanError> {
        if r > Self::MAX_R || usize::from(tail.len) >= Self::CAPACITY {
            return Err(PlanError::Overflow);
        }
        Ok(Self {
            len: tail.len + 1,
            packed: (u128::from(r) << TOP_SHIFT) | (tail.packed >> ROW_BITS),
        })
    }

    /// The row exponents, first level first.
    fn exponents(self) -> impl ExactSizeIterator<Item = u8> {
        (0..u32::from(self.len)).map(move |i| {
            ((self.packed >> (TOP_SHIFT - ROW_BITS * i)) & u128::from(Self::MAX_R)) as u8
        })
    }
}

/// One frontier schedule with its live auxiliary bits, proof elements and scaled work.
/// The elements and work include the shared exponent batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tail {
    aux: Option<AuxTables>,
    elements: u64,
    input_claims: u64,
    work: u128,
    live_bits: u64,
    #[cfg(any(test, feature = "fixture-generation"))]
    max_r: u8,
    rows: Rows,
}

impl Tail {
    /// The terminal level's column exponent from a first level of `2^log_N` bits.
    fn terminal_column_log(self, log_N: u8) -> Result<u8, PlanError> {
        let last = usize::from(self.rows.len).checked_sub(1);
        let mut n = log_N;
        for (index, r) in self.rows.exponents().enumerate() {
            if Some(index) == last {
                return n
                    .checked_sub(r)
                    .map(|_| Level::new(n, r, true).column_log())
                    .ok_or(PlanError::ScheduleGeometry);
            }
            n = Level::continuation(n, r).ok_or(PlanError::ScheduleGeometry)?;
        }
        Err(PlanError::ScheduleGeometry)
    }
}

/// The P5 inputs other than the version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ScheduleRequest {
    pub log_N: u8,
    pub defect_bits: u32,
    pub log_records: u8,
    pub fq_rows: u64,
    /// The Fq multiplications of the integer PIOP verifier.
    pub fq_multiplications: u64,
    /// The P8 late batch with both sparse dimensions, which every candidate pays.
    pub late: Option<Placement>,
    pub guards: bool,
}

/// The P3-P6 decision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Schedule {
    pub prime: PrimeSource,
    pub sites: FqSites,
    /// Expected Fq grind work under the source (exact at a fixed prime).
    pub expected_grind: Ratio,
    /// Expected sampler-replay work, rounded up; zero at a fixed prime.
    pub sampler_work: u64,
    pub levels: Levels,
    pub aux: Option<AuxRoot>,
    /// Bytes of the H and Fq elements, the late batch's included, without the auxiliary
    /// closing.
    pub plain_bytes: u64,
    /// `plain_bytes` plus the auxiliary closing.
    pub bytes: ExpectedBytes,
    /// Total BitZ verifier work in `WorkWeights` units, rounded up.
    pub work: u64,
    /// Exponentiations of the levels.
    pub exponentiations: u64,
}

/// The P5 cost. The generator uses zero work to compare its request-independent part.
fn cost(
    version: &BitzVersion,
    bytes: ExpectedBytes,
    work: u64,
    levels: u8,
    symbols: u64,
) -> Result<ExpectedBytes, PlanError> {
    if version.includes_xbigint() {
        return Ok(bytes);
    }
    bytes.add_whole((work >> 6) + (u64::from(levels) << 9) + (symbols >> 16))
}

/// Rows break ties by length, then lexicographically.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Score {
    cost: ExpectedBytes,
    bytes: ExpectedBytes,
    work: u64,
    grind: Ratio,
    symbols: u64,
    rows: Rows,
}

/// The parts of the best candidate its score does not hold.
struct Choice {
    prime: PrimeSource,
    sampler: u64,
    aux: Option<AuxRoot>,
    plain: u64,
}

struct SchedulePrices {
    pricing: Pricing,
    terminal_bound: TerminalColumnBound,
    rates: Vec<OnceLock<Result<Option<RateChoice>, PlanError>>>,
}

impl SchedulePrices {
    fn new(version: &BitzVersion, max_log: u8) -> Result<Self, PlanError> {
        let pricing = Pricing::new(&version.weights)?;
        let scaled_budget = weigh(pricing.scale, version.work_budget)?;
        Ok(Self {
            terminal_bound: TerminalColumnBound::from_budget(&pricing, scaled_budget)?,
            pricing,
            rates: (0..=max_log).map(|_| OnceLock::new()).collect(),
        })
    }

    fn canonical(version: &BitzVersion) -> Option<&'static Self> {
        static DEFAULT: OnceLock<Option<SchedulePrices>> = OnceLock::new();
        static XBIGINT: OnceLock<Option<SchedulePrices>> = OnceLock::new();
        if *version == BitzVersion::DEFAULT {
            DEFAULT
                .get_or_init(|| Self::new(&BitzVersion::DEFAULT, P1_LOG_N_LIMIT).ok())
                .as_ref()
        } else if *version == BitzVersion::XBIGINT {
            XBIGINT
                .get_or_init(|| Self::new(&BitzVersion::XBIGINT, P1_LOG_N_LIMIT).ok())
                .as_ref()
        } else {
            None
        }
    }
}

struct RequestFixed {
    base_elements: u64,
    fq_inputs: u64,
    fixed_work: u128,
    sites: FqSites,
    r_top: u8,
}

fn finish_schedule(
    log_N: u8,
    sites: FqSites,
    version: &BitzVersion,
    best: Option<(Score, Choice)>,
) -> Result<Option<Schedule>, PlanError> {
    let Some((score, choice)) = best else {
        return Ok(None);
    };
    let rows = score.rows.exponents().collect::<Vec<_>>();
    let levels = Levels::chain(log_N, &rows, version)?;
    let mut exponentiations = 0u64;
    for (i, &level) in levels.as_slice().iter().enumerate() {
        exponentiations = add(exponentiations, counts(level, i == 0).exps)?;
    }
    Ok(Some(Schedule {
        prime: choice.prime,
        sites,
        expected_grind: score.grind,
        sampler_work: choice.sampler,
        levels,
        aux: choice.aux,
        plain_bytes: choice.plain,
        bytes: score.bytes,
        work: score.work,
        exponentiations,
    }))
}

impl ScheduleRequest {
    fn fixed_costs(
        &self,
        version: &BitzVersion,
        pricing: &Pricing,
    ) -> Result<RequestFixed, PlanError> {
        if self.log_N > version.log_n_max {
            return Err(PlanError::ScheduleGeometry);
        }
        let (m, n) = (u64::from(self.log_records), u64::from(self.log_N));
        let fq_elements = self
            .fq_rows
            .checked_mul(3)
            .and_then(|rows| rows.checked_add(2 * m + 2 * n + 1))
            .ok_or(PlanError::Overflow)?;
        let fq_work = weigh(pricing.fq, self.fq_multiplications)?
            .checked_add(weigh(pricing.perm, m + n + 3)?)
            .ok_or(PlanError::Overflow)?;
        // Ordinary compressed Horner evaluation uses one product per sent coefficient.
        let (late_elements, late_work) = match self.late {
            None => (0, 0),
            Some(late) => {
                let elements = late.elements();
                let work = weigh(pricing.h, elements)?
                    .checked_add(weigh(pricing.perm, late.rounds())?)
                    .ok_or(PlanError::Overflow)?;
                (elements, work)
            }
        };
        Ok(RequestFixed {
            base_elements: add(fq_elements, late_elements)?,
            fq_inputs: u64::from(m != 0) + u64::from(n != 0),
            fixed_work: late_work.checked_add(fq_work).ok_or(PlanError::Overflow)?,
            sites: FqSites::new(self.log_records, self.log_N, self.guards),
            r_top: version.r_log_cap_for(self.log_N).min(self.log_N),
        })
    }

    /// P5: the least-score schedule over every allowed `r_max`, or `None` when no
    /// schedule meets the caps. Only the pinned execution model has a frontier table.
    pub(super) fn plan(&self, version: &BitzVersion) -> Result<Option<Schedule>, PlanError> {
        version.check_execution_model()?;
        // Sibling receipts often have identical P5 inputs. Keep only the last
        // result, keyed by every request field and the complete pricing model.
        thread_local! {
            static LAST: RefCell<Option<(ScheduleRequest, BitzVersion, Option<Schedule>)>> =
                const { RefCell::new(None) };
        }
        if let Some(schedule) = LAST.with_borrow(|last| {
            last.as_ref()
                .filter(|(request, model, _)| request == self && model == version)
                .map(|(_, _, schedule)| schedule.clone())
        }) {
            return Ok(schedule);
        }
        let prices = SchedulePrices::canonical(version);
        let schedule = self.select(version, prices, |n, r_max, pricing| {
            generate::tabled_bucket(n, r_max, version, pricing)
        })?;
        LAST.set(Some((*self, *version, schedule.clone())));
        Ok(schedule)
    }

    fn select<I>(
        &self,
        version: &BitzVersion,
        prepared: Option<&SchedulePrices>,
        mut candidates: impl FnMut(u8, u8, &Pricing) -> Result<I, PlanError>,
    ) -> Result<Option<Schedule>, PlanError>
    where
        I: IntoIterator<Item = Tail>,
    {
        if self.log_N > version.log_n_max {
            return Err(PlanError::ScheduleGeometry);
        }
        let local;
        let prices = if let Some(prices) = prepared {
            prices
        } else {
            local = SchedulePrices::new(version, self.log_N)?;
            &local
        };
        let SchedulePrices {
            pricing,
            terminal_bound,
            rates,
        } = prices;
        let scaled_budget = weigh(pricing.scale, version.work_budget)?;
        let fixed = self.fixed_costs(version, pricing)?;
        let mut best: Option<(Score, Choice)> = None;
        for r_max in 1..=fixed.r_top {
            let (prime, grind) = PrimeSource::choose(self.defect_bits, r_max, fixed.sites)?;
            if !prime.admissible(fixed.sites)? {
                continue;
            }
            let sampler = expected_charge(prime, version)?;
            let request_work = fixed
                .fixed_work
                .checked_add(weigh(pricing.scale, sampler)?)
                .ok_or(PlanError::Overflow)?;
            for tail in candidates(self.log_N, r_max, pricing)? {
                let terminal_column_log = tail.terminal_column_log(self.log_N)?;
                let aux = if let Some(tables) = tail.aux {
                    let log_capacity = tables.log_capacity();
                    let choice = rates
                        .get(usize::from(log_capacity))
                        .filter(|_| log_capacity <= self.log_N)
                        .ok_or(PlanError::ScheduleGeometry)?
                        .get_or_init(|| choose_rate(log_capacity, version))
                        .clone()?;
                    let Some(choice) = choice else { continue };
                    Some(AuxRoot {
                        live_bits: tail.live_bits,
                        log_capacity,
                        rate_log: choice.rate_log,
                        closing: choice.closing,
                        symbol_bytes: choice.symbol_bytes,
                    })
                } else {
                    None
                };
                if !terminal_bound.allows(terminal_column_log) {
                    continue;
                }
                let plain = add(tail.elements, fixed.base_elements)?
                    .checked_mul(ELEMENT_BYTES)
                    .ok_or(PlanError::Overflow)?;
                let derived = add(tail.input_claims, fixed.fq_inputs)?
                    .checked_mul(ELEMENT_BYTES)
                    .ok_or(PlanError::Overflow)?;
                let (combination_absorbed, combination_squeezed) =
                    combination_transcript_bytes(schedule_equation_count(tail.rows.len));
                let absorbed = add(add(plain, derived)?, combination_absorbed)?;
                let perm_work = weigh(
                    pricing.perm,
                    add(
                        absorbed.div_ceil(SPONGE_RATE),
                        combination_squeezed.div_ceil(SPONGE_RATE),
                    )?,
                )?;
                let scaled = tail
                    .work
                    .checked_add(request_work)
                    .and_then(|acc| acc.checked_add(perm_work))
                    .ok_or(PlanError::Overflow)?;
                if scaled > scaled_budget {
                    continue;
                }
                let work = pricing.units(scaled)?;
                let closing = aux.map_or(ExpectedBytes::default(), |root| root.closing);
                let bytes = closing.add_whole(plain)?;
                let symbols = aux.map_or(0, |root| root.symbol_bytes);
                let score = Score {
                    cost: cost(version, bytes, work, tail.rows.len, symbols)?,
                    bytes,
                    work,
                    grind,
                    symbols,
                    rows: tail.rows,
                };
                if best.as_ref().is_none_or(|(least, _)| score < *least) {
                    let choice = Choice {
                        prime,
                        sampler,
                        aux,
                        plain,
                    };
                    best = Some((score, choice));
                }
            }
        }
        finish_schedule(self.log_N, fixed.sites, version, best)
    }
}

/// P5 frontier chains that fit the geometric and arithmetic work caps before
/// charging the instance-specific P3 sampler, P4 PIOP and P8 late batch.
#[cfg(feature = "test-utils")]
pub fn domain_level_chains(version: &BitzVersion) -> Result<Vec<Levels>, PlanError> {
    version.check_execution_model()?;
    let pricing = Pricing::new(&version.weights)?;
    let budget = weigh(pricing.scale, version.work_budget)?;
    let terminal = TerminalColumnBound::from_budget(&pricing, budget)?;
    let mut chains = Vec::new();
    for n in 1..=version.log_n_max {
        for r in 1..=n.min(version.r_log_cap_for(n)) {
            for tail in generate::tabled_bucket(n, r, version, &pricing)? {
                if tail.work > budget || !terminal.allows(tail.terminal_column_log(n)?) {
                    continue;
                }
                let levels = Levels::chain(n, &tail.rows.exponents().collect::<Vec<_>>(), version)?;
                if tail.aux.is_some() && AuxRoot::planned(&levels, version)?.is_none() {
                    continue;
                }
                chains.push(levels);
            }
        }
    }
    Ok(chains)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the test constructs legal row chains and scores"
)]
mod score_tests {
    use super::*;

    // keep: (c) The terminal bound agrees with the exponent of the exact quotient.
    #[test]
    fn terminal_column_bound_matches_division() {
        for work in [0, 1, 2, 3, 7, 8, 9, 1 << 127, u128::MAX] {
            for budget in [
                0,
                1,
                work.saturating_sub(1),
                work,
                work.saturating_add(1),
                u128::MAX,
            ] {
                let bound = TerminalColumnBound::from_ratio(budget, work);
                for log in 0..=128 {
                    let expected = budget.checked_div(work).is_none_or(|columns| {
                        1_u128
                            .checked_shl(u32::from(log))
                            .is_some_and(|need| columns >= need)
                    });
                    assert_eq!(bound.allows(log), expected, "{budget} {work} {log}");
                }
            }
        }
    }

    // keep: (d) Schedule scoring follows the P5 tie order
    #[test]
    fn score_uses_p5_tie_order() {
        let chain = |[first, second, last]: [u8; 3]| {
            Rows::prepend(first, Rows::prepend(second, Rows::single(last)).unwrap()).unwrap()
        };
        let best = Score {
            cost: ExpectedBytes::new(1537, 0),
            bytes: ExpectedBytes::new(1, 0),
            work: 1,
            grind: Ratio::integer(1),
            symbols: 1,
            rows: chain([8, 8, 1]),
        };
        let later_exponent = Score {
            rows: chain([8, 9, 1]),
            ..best
        };
        let first_exponent = Score {
            rows: chain([9, 8, 1]),
            ..best
        };
        let more_levels = Score {
            rows: Rows::prepend(8, best.rows).unwrap(),
            ..best
        };
        let more_symbols = Score { symbols: 2, ..best };
        let more_grind = Score {
            grind: Ratio::new(3, 2).unwrap(),
            symbols: 0,
            ..best
        };
        let more_work = Score {
            work: 2,
            grind: Ratio::integer(0),
            ..best
        };
        let more_bytes = Score {
            bytes: ExpectedBytes::new(1, 1),
            work: 0,
            ..best
        };
        assert!(best < later_exponent);
        assert!(later_exponent < first_exponent);
        assert!(first_exponent < more_levels);
        assert!(more_levels < more_symbols);
        assert!(more_symbols < more_grind);
        assert!(more_grind < more_work);
        assert!(more_work < more_bytes);
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the checked test chains and their prices must exist"
)]
mod zero_column_tests {
    use super::*;
    use generate::candidates;

    // keep: (c) Widening the terminal columns changes every shared forest layer
    #[test]
    fn zero_column_terminal_prices_the_complete_chain() {
        let version = BitzVersion::DEFAULT;
        let price = |terminal_r| {
            let levels = Levels::chain(9, &[8, terminal_r], &version).unwrap();
            let terminal = levels.terminal().unwrap();
            let columns = terminal
                .column_log()
                .max(levels.first().unwrap().column_log());
            let forest = batch_counts(8, columns, 2, &version).unwrap();
            assert_eq!(levels.sent_values(), forest.elements);
            (forest.elements, counts(terminal, false).elements)
        };
        let (narrow, one) = price(8);
        let (wide, four) = price(6);
        assert_eq!(wide - narrow, 16);
        assert_eq!((one, four), (1, 4));

        let [unguarded, guarded] = [false, true].map(|guards| {
            let [(grind_at_eight, sampler_at_eight), (grind_at_nine, sampler_at_nine)] = [8, 9]
                .map(|r_max| {
                    // A first row exponent of 8 leaves a terminal table of exponent 9.
                    // Changing the terminal from 8 to 9 removes its column axis and changes P3.
                    let log_N = 10;
                    let tail = candidates(log_N, r_max, &version)
                        .unwrap()
                        .into_iter()
                        .find(|tail| tail.rows.exponents().eq([8, r_max]))
                        .unwrap();
                    let plan = |defect_bits, work_budget| {
                        let request = ScheduleRequest {
                            log_N,
                            defect_bits,
                            log_records: 1,
                            fq_rows: 0,
                            fq_multiplications: 0,
                            late: None,
                            guards,
                        };
                        request
                            .select(
                                &BitzVersion {
                                    work_budget,
                                    ..version
                                },
                                None,
                                |_, bucket, _| Ok((bucket == r_max).then_some(tail).into_iter()),
                            )
                            .unwrap()
                    };
                    let fixed = plan(64, version.work_budget).unwrap();
                    let sampled = plan(128, version.work_budget).unwrap();
                    assert!(matches!(fixed.prime, PrimeSource::Fixed { .. }));
                    assert!(matches!(sampled.prime, PrimeSource::Sampled { .. }));
                    assert!(sampled.prime.admissible(sampled.sites).unwrap());
                    assert!(sampled.sampler_work > 0);
                    assert_eq!(sampled.work, fixed.work + sampled.sampler_work);
                    assert_eq!(plan(128, sampled.work - 1), None);
                    assert_eq!(plan(128, sampled.work).as_ref(), Some(&sampled));
                    (sampled.expected_grind, sampled.sampler_work)
                });
            assert_ne!(sampler_at_eight, sampler_at_nine);
            assert!(grind_at_eight < grind_at_nine);
            [grind_at_eight, grind_at_nine]
        });
        for (unguarded, guarded) in unguarded.into_iter().zip(guarded) {
            assert!(unguarded < guarded);
        }
    }
}
