//! The one-lane zero-check `SpartanOuter`, `sum eq(tau,
//! (i, j)) (A B′ + C″)` over 64 rows and `T` cycles, with its trace-sized
//! passes in [`CpuLane`]'s host tables.
//!
//! A regular cycle's lane is three bit words, `A = LaneA`, `B′ = LaneB` and
//! `C″ = LaneC`, plus a `θ⁴` row-0 term on `B′` under [`RIGHT_KEY_BIT`] and on
//! `C″` under [`LESS_THAN`]. Every other cycle is irregular and keeps its 64
//! field rows of each table. The six row rounds sum the regular cycles' words
//! in the position passes of [`crate::outer::f2`] plus the
//! irregular cycles exactly from their field rows. The sixth round's challenge
//! closes the rows: the first cycle round sums every regular cycle's words
//! lifted at `eq(rho, ·)` and every irregular cycle's bound rows as its
//! patch. The later cycle rounds and the
//! final bind are [`crate::round::outer::OuterDense`]'s.

use crate::error::BinaryJoltKernelError;
use crate::outer::f2::{DenseReady, Geometry, OuterError, PositionRecipe};
use crate::par::CycleChunks;
use crate::round::eq::{eq_round, eq_table};
use crate::round::outer::{
    at_one, message, DenseChunks, OuterCycles, OuterDense, OuterRequest, Permitted, RowPrefix,
};
use crate::round::{
    merge, residual_pair, sealed::Sealed, CallAuthority, Member, RoundCall, RoundEngine,
    RoundError, Step, TerminalCall,
};
use crate::router::cycle::CycleSupport;
use crate::source::LaneBlockError;
use binary_jolt_arith::rows::{LaneValues, LANE_ROWS};
use binary_jolt_arith::BitLinearMap;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use thiserror::Error;

mod cpu;

pub use cpu::CpuLane;
use cpu::CpuLaneTables;

const ZERO: F128 = F128::from_raw(0);
/// `θ⁴`, the component of the row-0 `RightKeyBit` and `LessThan` terms.
pub const THETA_4: F128 = F128::from_raw(1 << 4);

pub use binary_jolt_arith::LANE_ROW_VARIABLES;

/// Flag bit of a regular cycle whose row-0 `B′` carries `θ⁴`.
pub const RIGHT_KEY_BIT: u8 = 1;
/// Flag bit of a regular cycle whose row-0 `C″` carries `θ⁴`.
pub const LESS_THAN: u8 = 2;
/// Flag bit of an irregular cycle: its words and other flag bits are zero and
/// its value after the row rounds is the member's patch.
pub const IRREGULAR: u8 = 4;

/// An irregular cycle's field rows `A`, `B′`, `C″`, 64 each.
pub type IrregularRows = (usize, [Vec<F128>; 3]);

/// Why [`LaneSplit::split_into`] stopped.
#[derive(Debug, PartialEq, Eq, Error)]
pub enum LaneSplitError<E> {
    /// The end of the requested cycle range does not fit in `usize`.
    #[error("{len} cycles from {first} overflow the cycle index")]
    Range { first: usize, len: usize },
    /// The lane read failed.
    #[error(transparent)]
    Lane(E),
}

/// The lane of every cycle split as the member reads it: the bit lanes and
/// flags of each regular cycle, and the field rows of each irregular cycle,
/// whose words read zero and whose flags read [`IRREGULAR`].
pub struct LaneSplit {
    pub words: Vec<[u64; 3]>,
    pub flags: Vec<u8>,
    pub irregular: Vec<IrregularRows>,
}

/// Whether `values` meets the regular form: `A` a bit lane; `B′` the lane
/// `LaneB` plus a row-0 `θ⁴` bit; `C″` with zero residual and control
/// components and a row-0 `θ⁴` bit; `E = 0` on every row; and the lane-source
/// contract.
fn regular(values: &LaneValues) -> bool {
    values.is_regular()
}

/// The field rows `A`, `B′`, `C″` of `cycle`, whose lane is `values`, as the
/// member reads an irregular cycle.
pub fn irregular_rows(cycle: usize, values: &LaneValues) -> IrregularRows {
    let mut rows: [Vec<F128>; 3] = std::array::from_fn(|_| Vec::with_capacity(LANE_ROWS));
    for i in 0..LANE_ROWS {
        let row = values.row(i).unwrap_or([ZERO; 3]);
        for (table, value) in rows.iter_mut().zip(row) {
            table.push(value);
        }
    }
    (cycle, rows)
}

impl LaneSplit {
    /// Reads `lane(j)` for every `j < cycles`, in parallel. Errors return the
    /// lowest failing cycle's error.
    pub fn collect<E: Send>(
        cycles: usize,
        lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
    ) -> Result<Self, E> {
        Self::collect_with_overrides(cycles, &lane, None, &lane)
    }

    /// Uses `overridden_lane` on the cycles in `overrides` and `lane` elsewhere.
    pub fn collect_with_overrides<E: Send>(
        cycles: usize,
        lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
        overrides: Option<&CycleSupport>,
        overridden_lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
    ) -> Result<Self, E> {
        let mut words = vec![[0; 3]; cycles];
        let mut flags = vec![0; cycles];
        let irregular =
            Self::split_in_range(0, &mut words, &mut flags, lane, overrides, overridden_lane)?;
        Ok(Self {
            words,
            flags,
            irregular,
        })
    }

    /// Like [`Self::collect_with_overrides`], reusing `tail` for every cycle in
    /// `prefix..cycles` when `tail` is regular and `prefix < cycles`.
    pub fn collect_with_regular_tail<E: Send>(
        cycles: usize,
        prefix: usize,
        lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
        overrides: Option<&CycleSupport>,
        overridden_lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
        tail: LaneValues,
    ) -> Result<Self, E> {
        if prefix >= cycles || !regular(&tail) {
            return Self::collect_with_overrides(cycles, lane, overrides, overridden_lane);
        }
        let mut words = vec![[0; 3]; cycles];
        let mut flags = vec![0; cycles];
        let irregular = Self::split_in_range(
            0,
            &mut words[..prefix],
            &mut flags[..prefix],
            lane,
            overrides,
            overridden_lane,
        )?;
        let tail_word = [tail.a[0], tail.b[0], tail.c[0]];
        let tail_flag =
            ((tail.b[4] & 1) as u8 * RIGHT_KEY_BIT) | ((tail.c[4] & 1) as u8 * LESS_THAN);
        words[prefix..]
            .par_chunks_mut(1 << 14)
            .for_each(|chunk| chunk.fill(tail_word));
        flags[prefix..]
            .par_chunks_mut(1 << 14)
            .for_each(|chunk| chunk.fill(tail_flag));
        Ok(Self {
            words,
            flags,
            irregular,
        })
    }

    /// Reads `lane(first + k)` for every `k < words.len()`, in parallel, and
    /// writes cycle `first + k` into `words[k]` and `flags[k]` as
    /// [`collect`](Self::collect) splits it; an irregular cycle's words are
    /// zero. Returns the irregular cycles' rows in increasing cycle order.
    /// `flags` must be as long as `words`: the cycles past the shorter of the
    /// two are not read. A cycle range whose end overflows `usize` is refused
    /// before any read. Lane errors return the lowest failing cycle's error.
    pub fn split_into<E: Send>(
        first: usize,
        words: &mut [[u64; 3]],
        flags: &mut [u8],
        lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
    ) -> Result<Vec<IrregularRows>, LaneSplitError<E>> {
        let len = words.len().min(flags.len());
        if first.checked_add(len).is_none() {
            return Err(LaneSplitError::Range { first, len });
        }
        Self::split_in_range(first, words, flags, &lane, None, &lane).map_err(LaneSplitError::Lane)
    }

    /// [`split_into`](Self::split_into) for a cycle range that ends within
    /// `usize`.
    fn split_in_range<E: Send>(
        first: usize,
        words: &mut [[u64; 3]],
        flags: &mut [u8],
        lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
        overrides: Option<&CycleSupport>,
        overridden_lane: impl Fn(usize) -> Result<LaneValues, E> + Sync,
    ) -> Result<Vec<IrregularRows>, E> {
        let chunk = words
            .len()
            .div_ceil(rayon::current_num_threads().max(1) * 4)
            .max(1);
        let parts = words
            .par_chunks_mut(chunk)
            .zip(flags.par_chunks_mut(chunk))
            .enumerate()
            .map(|(index, (words, flags))| {
                let mut irregular = Vec::new();
                let first_cycle = first + index * chunk;
                let end = first_cycle + words.len().min(flags.len());
                let mut rows = (first_cycle..end).zip(words.iter_mut().zip(flags));
                let mut write = |(cycle, (word, flag)): (usize, (&mut [u64; 3], &mut u8)),
                                 values: LaneValues| {
                    if regular(&values) {
                        *word = [values.a[0], values.b[0], values.c[0]];
                        *flag = ((values.b[4] & 1) as u8 * RIGHT_KEY_BIT)
                            | ((values.c[4] & 1) as u8 * LESS_THAN);
                    } else {
                        *word = [0; 3];
                        *flag = IRREGULAR;
                        irregular.push(irregular_rows(cycle, &values));
                    }
                };
                let mut next = first_cycle;
                for (cycle, _) in overrides
                    .into_iter()
                    .flat_map(|support| support.entries_in(first_cycle..end))
                {
                    for row in rows.by_ref().take(cycle - next) {
                        let values = lane(row.0)?;
                        write(row, values);
                    }
                    if let Some(row) = rows.next() {
                        write(row, overridden_lane(cycle)?);
                    }
                    next = cycle + 1;
                }
                for row in rows {
                    let values = lane(row.0)?;
                    write(row, values);
                }
                Ok(irregular)
            })
            .collect::<Vec<Result<_, E>>>();
        let mut irregular = Vec::new();
        for part in parts {
            irregular.extend(part?);
        }
        Ok(irregular)
    }

    pub fn cycles(&self) -> usize {
        self.words.len()
    }
}

struct LaneDimensions {
    prefix: RowPrefix,
    chunks: CycleChunks,
    cycle_chunks: Vec<CycleChunks>,
}

impl LaneDimensions {
    fn check(cycles: usize, tau: &[F128]) -> Result<Self, OuterError> {
        if cycles < 2 || !cycles.is_power_of_two() || cycles > isize::MAX as usize / 16 {
            return Err(OuterError::Cycles { cycles });
        }
        let log_t = cycles.ilog2() as usize;
        if tau.len() != LANE_ROW_VARIABLES + log_t {
            return Err(OuterError::PointLength {
                expected: LANE_ROW_VARIABLES + log_t,
                actual: tau.len(),
            });
        }
        let prefix = RowPrefix::new(tau, LANE_ROW_VARIABLES)?;
        let chunks = CycleChunks::new(log_t, 0)?;
        let _ = chunks.split_point(&tau[LANE_ROW_VARIABLES..])?;
        let cycle_chunks = (1..=log_t)
            .map(|round| CycleChunks::new(log_t, round))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            prefix,
            chunks,
            cycle_chunks,
        })
    }
}

/// The handoff after the sixth row round: the row equality `eq(rho, i)` at
/// the bound row point, the irregular cycles' bound rows `[A, B′, C″](rho)`
/// in increasing cycle order, and the cycle equality, which has bound nothing.
pub struct LaneHandoff<'a> {
    pub weights: &'a [F128; 64],
    pub patches: Vec<(usize, [F128; 3])>,
    pub eq: &'a GruenSplitEqPolynomial<F128>,
}

impl LaneHandoff<'_> {
    /// Whether the first cycle round sums `q(1)`.
    pub fn at_one(&self) -> bool {
        at_one(self.eq)
    }

    /// The lift of a lane word at the bound row point.
    pub fn lift(&self) -> BitLinearMap<F128> {
        BitLinearMap::new(self.weights)
    }

    /// The `θ⁴` row-0 term at the bound row point, added to `B′` under
    /// [`RIGHT_KEY_BIT`] and to `C″` under [`LESS_THAN`].
    pub fn row_zero(&self) -> F128 {
        THETA_4 * self.weights[0]
    }
}

impl Permitted<RoundCall> for LaneHandoff<'_> {}

/// Backend operations for the trace-sized lane passes.
pub trait LaneTables: OuterDense {
    type Lanes;

    fn position(
        context: &Self::Context,
        lanes: &mut Self::Lanes,
        request: &OuterRequest<'_, PositionRecipe<'_>>,
    ) -> Result<[F128; 3], OuterError>;

    fn cycle_first(
        context: &Self::Context,
        lanes: Self::Lanes,
        request: OuterRequest<'_, LaneHandoff<'_>>,
    ) -> Result<DenseReady<Self>, OuterError>;
}

/// An irregular cycle: its index, its cycle equality weight, and its rows
/// `A`, `B′`, `C″`, bound in place low variable first.
struct Irregular {
    cycle: usize,
    weight: F128,
    rows: [Vec<F128>; 3],
}

enum Phase<B: LaneTables> {
    Rows {
        lanes: B::Lanes,
        irregular: Vec<Irregular>,
    },
    /// Boxed: the packed cycle state holds the 64 row weights.
    Cycles(Box<OuterCycles<B>>),
    Retired,
}

/// The lane member: `6 + log T` degree-three rounds, row coordinates first,
/// each part low variable first.
pub struct OuterLaneRows<B: LaneTables = CpuLane> {
    rounds: usize,
    prefix: RowPrefix,
    point: Vec<F128>,
    chunks: DenseChunks,
    phase: Phase<B>,
}

/// The lane member under the round engine.
pub type OuterLaneRowsCore<B = CpuLane> = RoundEngine<OuterLaneRows<B>>;

fn kernel_error(error: OuterError) -> SumcheckError<F128> {
    BinaryJoltKernelError::from(error).into()
}

impl RoundEngine<OuterLaneRows> {
    /// The member over every cycle's lane `words` and `flags` and the
    /// irregular cycles' rows at the low-first point `tau` of `6 + log T`
    /// coordinates. Refuses irregular cycles out of order or out of range;
    /// the relation is required of the witness and not checked.
    pub fn from_words(
        words: Vec<[u64; 3]>,
        flags: Vec<u8>,
        irregular: Vec<IrregularRows>,
        tau: &[F128],
    ) -> Result<Self, OuterError> {
        Self::construct((), |(), authority| {
            let cycles = words.len();
            let LaneDimensions {
                prefix,
                chunks,
                cycle_chunks,
            } = LaneDimensions::check(cycles, tau)?;
            let _member = authority?;
            let indices = irregular_indices(&irregular, cycles)?;
            tracing::info!(name: "lane.irregular_count", entries = irregular.len());
            // Entry `cycle` of the cycle equality `eq(tau[6..], ·)` is one
            // product of its low and high halves, split as `chunks` splits
            // the cycles.
            let (low, high) = chunks.split_point(&prefix.tau()[LANE_ROW_VARIABLES..])?;
            let (low, high) = (eq_table(low, None), eq_table(high, None));
            let irregular = irregular
                .into_par_iter()
                .map(|(cycle, rows)| Irregular {
                    cycle,
                    weight: low[cycle % low.len()] * high[cycle / low.len()],
                    rows,
                })
                .collect();
            let lanes = CpuLaneTables::new(
                words,
                flags,
                &indices,
                Geometry {
                    chunks,
                    lo: low,
                    hi: high,
                },
            )?;
            Ok(OuterLaneRows {
                rounds: prefix.tau().len(),
                prefix,
                point: Vec::with_capacity(LANE_ROW_VARIABLES),
                chunks: DenseChunks(cycle_chunks),
                phase: Phase::Rows { lanes, irregular },
            })
        })
    }
}

fn irregular_indices(irregular: &[IrregularRows], cycles: usize) -> Result<Vec<usize>, OuterError> {
    let ordered = irregular.par_windows(2).all(|pair| pair[0].0 < pair[1].0);
    let fits = irregular.last().is_none_or(|(cycle, _)| *cycle < cycles)
        && irregular
            .par_iter()
            .all(|(_, rows)| rows.iter().all(|row| row.len() == LANE_ROWS));
    if !ordered || !fits {
        return Err(OuterError::LaneBlock(LaneBlockError {
            start: irregular.first().map_or(0, |(cycle, _)| *cycle),
            len: irregular.len(),
            cycles,
        }));
    }
    Ok(irregular.par_iter().map(|(cycle, _)| *cycle).collect())
}

/// An irregular cycle's part of row round `k`: `q(0)`, the leading
/// coefficient and `q(1)`, at the unbound rows' equality weights `rho`.
fn irregular_sums(irregular: &[Irregular], rho: &[F128]) -> [F128; 3] {
    irregular
        .par_iter()
        .map(|Irregular { weight, rows, .. }| {
            let [a, b, c] = rows;
            let mut inner = [F128Accumulator::default(); 3];
            for (((a, b), c), &w) in a
                .as_chunks::<2>()
                .0
                .iter()
                .zip(b.as_chunks::<2>().0)
                .zip(c.as_chunks::<2>().0)
                .zip(rho)
            {
                residual_pair::<true>(&mut inner, w, [*a, *b, *c]);
            }
            let mut sums = [F128Accumulator::default(); 3];
            for (sum, value) in sums.iter_mut().zip(inner) {
                sum.fmadd(*weight, value.reduce());
            }
            sums
        })
        .reduce(|| [F128Accumulator::default(); 3], merge)
        .map(Accumulator::reduce)
}

fn bind_rows(irregular: &mut [Irregular], r: F128) {
    irregular.par_iter_mut().for_each(|Irregular { rows, .. }| {
        for table in rows {
            let half = table.len() / 2;
            for i in 0..half {
                table[i] = table[2 * i] + r * (table[2 * i] + table[2 * i + 1]);
            }
            table.truncate(half);
        }
    });
}

impl<B: LaneTables> OuterLaneRows<B> {
    fn row_round(
        &mut self,
        context: &B::Context,
        authority: CallAuthority<'_, RoundCall>,
        mut lanes: B::Lanes,
        irregular: Vec<Irregular>,
        round: usize,
        claim: F128,
    ) -> Result<(Phase<B>, UnivariatePoly<F128>), SumcheckError<F128>> {
        if round < LANE_ROW_VARIABLES {
            let linear = self.prefix.linear(round);
            let rho = eq_table(&self.prefix.tau()[round + 1..LANE_ROW_VARIABLES], None);
            let recipe = PositionRecipe {
                k: round,
                point: &self.point,
                rho: &rho,
                at_one: linear.1 == ZERO,
            };
            let request = authority.request(self.prefix.tau(), recipe);
            let lane = B::position(context, &mut lanes, &request).map_err(kernel_error)?;
            let extra = irregular_sums(&irregular, &rho);
            let message = message(
                round,
                linear,
                lane[0] + extra[0],
                lane[1] + extra[1],
                claim,
                || Ok(lane[2] + extra[2]),
            )?;
            return Ok((Phase::Rows { lanes, irregular }, message));
        }
        let weights: [F128; 64] = eq_table(&self.point, None)
            .try_into()
            .map_err(|_| BinaryJoltKernelError::from(OuterError::Round(RoundError::EmptyPoint)))?;
        let patches = irregular
            .into_par_iter()
            .map(|Irregular { cycle, rows, .. }| (cycle, [rows[0][0], rows[1][0], rows[2][0]]))
            .collect();
        let eq = self
            .prefix
            .cycle_eq()
            .map_err(BinaryJoltKernelError::from)?;
        let linear = eq_round(&eq)?.linear_evals();
        let handoff = LaneHandoff {
            weights: &weights,
            patches,
            eq: &eq,
        };
        let request = authority.request(self.prefix.tau(), handoff);
        let (banks, state, sums) = B::cycle_first(context, lanes, request).map_err(kernel_error)?;
        let message = message(round, linear, sums[0], sums[1], claim, || Ok(sums[2]))?;
        Ok((
            Phase::Cycles(Box::new(OuterCycles::new(banks, state, eq))),
            message,
        ))
    }
}

impl<B: LaneTables> Sealed for OuterLaneRows<B> {}

impl<B: LaneTables> Member for OuterLaneRows<B> {
    type Backend = B;
    type Terminal = [F128; 3];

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
        let _phase = match round {
            0 => tracing::info_span!("lane.row.b0"),
            1 => tracing::info_span!("lane.row.b1"),
            2 => tracing::info_span!("lane.row.b2"),
            3 => tracing::info_span!("lane.row.b3"),
            4 => tracing::info_span!("lane.row.b4"),
            5 => tracing::info_span!("lane.row.b5"),
            LANE_ROW_VARIABLES => tracing::info_span!("lane.cycle_first"),
            _ => tracing::info_span!("lane.dense"),
        }
        .entered();
        if let Step::Bind { challenge, .. } = step {
            self.prefix.bind(round, challenge);
            if round <= LANE_ROW_VARIABLES {
                self.point.push(challenge);
                if let Phase::Rows { irregular, .. } = &mut self.phase {
                    bind_rows(irregular, challenge);
                }
            }
        }
        let (phase, message) = match (std::mem::replace(&mut self.phase, Phase::Retired), step) {
            (Phase::Rows { lanes, irregular }, _) => {
                self.row_round(context, authority, lanes, irregular, round, claim)?
            }
            (Phase::Cycles(mut cycles), Step::Bind { challenge, .. }) => {
                let message = cycles.round(
                    context,
                    authority,
                    self.prefix.tau(),
                    round,
                    round - LANE_ROW_VARIABLES,
                    challenge,
                    claim,
                    &self.chunks,
                )?;
                (Phase::Cycles(cycles), message)
            }
            (Phase::Cycles(_), Step::Start) | (Phase::Retired, _) => {
                return Err(SumcheckError::MissingEvaluationSource {
                    kind: "lane outer phase",
                })
            }
        };
        self.phase = phase;
        Ok(message)
    }

    fn finish(
        &mut self,
        context: &B::Context,
        authority: CallAuthority<'_, TerminalCall>,
        challenge: F128,
    ) -> Result<[F128; 3], SumcheckError<F128>> {
        let _phase = tracing::info_span!("lane.terminal").entered();
        let Phase::Cycles(cycles) = std::mem::replace(&mut self.phase, Phase::Retired) else {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "lane outer phase",
            });
        };
        cycles.finish(context, authority, self.prefix.tau(), challenge)
    }

    fn retire(&mut self) {
        self.phase = Phase::Retired;
    }
}
