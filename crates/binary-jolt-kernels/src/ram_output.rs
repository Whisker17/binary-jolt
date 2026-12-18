//! RAM-output sum-check for the experiment in RV64I hash-based Jolt over binary fields.
//! The equality, mask and lifted difference are extended independently. Only the
//! mask window is materialised; disjoint dyadic siblings fold the rest of RAM.

use crate::error::BinaryJoltKernelError;
use crate::memory::{fold_words, MemoryError};
use crate::par::CycleChunks;
use crate::round::eq::{bind_eq, eq_round, split_eq};
use crate::round::RoundError;
use binary_jolt_arith::BitLinearMap;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// Invalid final-RAM, public-memory or equality geometry.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RamOutputError {
    #[error("final RAM has {words} words, expected a power of two of at least two")]
    Words { words: usize },
    #[error("mask {start}..{end} is outside {words} words or reversed")]
    Mask {
        start: usize,
        end: usize,
        words: usize,
    },
    #[error("public memory has {actual} words, expected {expected}")]
    IoLength { expected: usize, actual: usize },
    #[error("equality point has {actual} coordinates, expected {expected}")]
    PointLength { expected: usize, actual: usize },
    #[error(transparent)]
    Round(#[from] RoundError),
}

/// Canonical final-RAM, mask, public-memory and equality-point geometry shared
/// by CPU and device producers. Returns the number of address rounds.
pub fn validate_ram_output_geometry(
    words: usize,
    mask: &Range<usize>,
    io_len: usize,
    point_len: usize,
) -> Result<usize, RamOutputError> {
    if words < 2 || !words.is_power_of_two() {
        return Err(RamOutputError::Words { words });
    }
    if mask.start > mask.end || mask.end > words {
        return Err(RamOutputError::Mask {
            start: mask.start,
            end: mask.end,
            words,
        });
    }
    if io_len != mask.len() {
        return Err(RamOutputError::IoLength {
            expected: mask.len(),
            actual: io_len,
        });
    }
    let rounds = words.ilog2() as usize;
    if point_len != rounds {
        return Err(RamOutputError::PointLength {
            expected: rounds,
            actual: point_len,
        });
    }
    Ok(rounds)
}

struct Window {
    words: Arc<Vec<u64>>,
    lift: Arc<BitLinearMap<F128>>,
    eq: GruenSplitEqPolynomial<F128>,
    point: Vec<F128>,
    start: usize,
    cells: [Vec<F128>; 3],
}

enum State {
    Round(usize),
    LastBind,
    Finished,
    Failed,
}

/// Degree-three output check, binding low address bits first. Storage is bounded
/// by the mask window plus its boundary cells; every final word is lifted once.
/// No check establishes that the words, public memory or bit lift belong to the
/// statement. The caller supplies those tables and the correct input claim.
pub struct RamOutputCore {
    window: Option<Window>,
    rounds: usize,
    state: State,
    value: F128,
}

impl RamOutputCore {
    /// Proves `sum_k eq(tau,k) * Mask(k) * lift(final[k] ^ io[k])`.
    /// `io` contains exactly the mask's words. Empty masks are accepted anywhere
    /// in `0..=final_words.len()`. The address point has the logarithm of the
    /// power-of-two word count coordinates. No separate address-bit cap applies.
    pub fn new(
        final_words: Arc<Vec<u64>>,
        mask: Range<usize>,
        io: &[u64],
        lift: Arc<BitLinearMap<F128>>,
        tau: &[F128],
    ) -> Result<Self, RamOutputError> {
        let words = final_words.len();
        let rounds = validate_ram_output_geometry(words, &mask, io.len(), tau.len())?;
        let eq = split_eq(tau, None)?;
        let capacity = if mask.is_empty() {
            2
        } else {
            (mask.len() + 2).min(words)
        };
        let mut cells: [Vec<F128>; 3] = std::array::from_fn(|_| unsafe_allocate_zero_vec(capacity));
        let start = if mask.is_empty() {
            for column in &mut cells {
                column.truncate(1);
            }
            cells[1][0] = lift.evaluate(final_words[0]);
            0
        } else {
            for column in &mut cells {
                column.truncate(mask.len());
            }
            let [indicator, values, public] = &mut cells;
            indicator
                .par_chunks_mut(4096)
                .zip(values.par_chunks_mut(4096))
                .zip(public.par_chunks_mut(4096))
                .enumerate()
                .for_each(|(chunk, ((indicator, values), public))| {
                    let offset = chunk * 4096;
                    for i in 0..indicator.len() {
                        let word = io[offset + i];
                        indicator[i] = ONE;
                        values[i] = lift.evaluate(final_words[mask.start + offset + i] ^ word);
                        public[i] = lift.evaluate(word);
                    }
                });
            mask.start
        };
        Ok(Self {
            window: Some(Window {
                words: final_words,
                lift,
                eq,
                point: Vec::with_capacity(rounds),
                start,
                cells,
            }),
            rounds,
            state: State::Round(0),
            value: ZERO,
        })
    }

    /// Extension of the entire final RAM at the completed challenge point.
    /// Read after `finish_rounds`; that call releases the words and window tables.
    pub fn final_value(&self) -> F128 {
        self.value
    }
}

impl Window {
    fn outside(&self, cell: usize) -> Result<[F128; 3], MemoryError> {
        let width = 1_usize << self.point.len();
        let values = fold_words(
            &self.words[cell * width..(cell + 1) * width],
            &self.lift,
            &self.point,
        )?;
        Ok([ZERO, values[0], ZERO])
    }

    fn align(&mut self) -> Result<(), MemoryError> {
        if self.start & 1 != 0 {
            let cell = self.outside(self.start - 1)?;
            for (column, value) in self.cells.iter_mut().zip(cell) {
                column.insert(0, value);
            }
            self.start -= 1;
        }
        if self.cells[0].len() & 1 != 0 {
            let cell = self.outside(self.start + self.cells[0].len())?;
            for (column, value) in self.cells.iter_mut().zip(cell) {
                column.push(value);
            }
        }
        Ok(())
    }

    fn bind(&mut self, challenge: F128) -> Result<(), RoundError> {
        for column in &mut self.cells {
            F128::fold_adjacent_assign(column, challenge);
            column.truncate(column.len() / 2);
        }
        self.start /= 2;
        self.point.push(challenge);
        bind_eq(&mut self.eq, challenge)
    }

    fn sums<const ENDPOINT: bool>(&self) -> Result<[F128; 3], MemoryError> {
        let inner = self.eq.e_in_current();
        let outer = self.eq.e_out_current();
        let geometry = CycleChunks::new(self.words.len().ilog2() as usize, self.point.len() + 1)?;
        let chunk_blocks = geometry.chunk_len() / inner.len();
        let start = self.start / 2;
        let end = start + self.cells[0].len() / 2;
        let first_block = start / inner.len();
        let last_block = end.div_ceil(inner.len());
        let sums = outer[first_block..last_block]
            .par_chunks(chunk_blocks)
            .enumerate()
            .map(|(chunk, weights)| {
                let mut sums = [F128Accumulator::default(); 3];
                for (block_index, &weight) in weights.iter().enumerate() {
                    let block_start =
                        (first_block + chunk * chunk_blocks + block_index) * inner.len();
                    let begin = start.saturating_sub(block_start);
                    let stop = (end - block_start).min(inner.len());
                    let mut block = [F128Accumulator::default(); 3];
                    // Pairs outside the window have two zero mask endpoints.
                    for (i, &weight) in inner[begin..stop].iter().enumerate() {
                        let lo = 2 * (block_start + begin + i - start);
                        let hi = lo + 1;
                        let mask = &self.cells[0];
                        let values = &self.cells[1];
                        block[0].fmadd(weight, mask[lo] * values[lo]);
                        block[1].fmadd(weight, (mask[lo] + mask[hi]) * (values[lo] + values[hi]));
                        if ENDPOINT {
                            block[2].fmadd(weight, mask[hi] * values[hi]);
                        }
                    }
                    for i in 0..if ENDPOINT { 3 } else { 2 } {
                        sums[i].fmadd(weight, block[i].reduce());
                    }
                }
                sums
            })
            .reduce(
                || [F128Accumulator::default(); 3],
                |mut a, b| {
                    for (a, b) in a.iter_mut().zip(b) {
                        a.merge(b);
                    }
                    a
                },
            )
            .map(Accumulator::reduce);
        Ok(sums)
    }
}

impl ProveRounds<F128> for RamOutputCore {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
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
                kind: "RAM output previous challenge",
            });
        }
        let Some(window) = &mut self.window else {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM output window",
            });
        };
        self.state = State::Failed;
        if let Some(challenge) = bind {
            window
                .bind(challenge)
                .map_err(BinaryJoltKernelError::from)?;
        }
        window.align().map_err(BinaryJoltKernelError::from)?;
        let (_, eq_one) = eq_round(&window.eq)?.linear_evals();
        let sums = if round == 0 || eq_one == ZERO {
            window.sums::<true>()
        } else {
            window.sums::<false>()
        }
        .map_err(BinaryJoltKernelError::from)?;
        let poly = ram_output_round(&window.eq, sums, previous_claim, round)?;
        self.state = if round + 1 == self.rounds {
            State::LastBind
        } else {
            State::Round(round + 1)
        };
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if !matches!(self.state, State::LastBind) {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM output final challenge",
            });
        }
        let Some(window) = self.window.take() else {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "RAM output window",
            });
        };
        self.value = window.cells[1][0]
            + window.cells[2][0]
            + bind
                * (window.cells[1][0]
                    + window.cells[2][0]
                    + window.cells[1][1]
                    + window.cells[2][1]);
        self.state = State::Finished;
        Ok(())
    }
}

/// Canonical degree-three reply from the equality factor and the mask/value
/// constant, leading and endpoint sums. Device producers return only these sums.
/// The endpoint is needed at round zero and whenever the equality at one vanishes.
pub fn ram_output_round(
    eq: &GruenSplitEqPolynomial<F128>,
    sums: [F128; 3],
    previous_claim: F128,
    round: usize,
) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
    let eq = eq_round(eq)?;
    let (eq_zero, eq_one) = eq.linear_evals();
    if round == 0 {
        let actual = eq_zero * sums[0] + eq_one * sums[2];
        if actual != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            });
        }
    }
    let one = eq
        .recover_q_one(sums[0], previous_claim, || sums[2])
        .map_err(|actual| SumcheckError::RoundCheckFailed {
            round,
            expected: previous_claim,
            actual,
        })?;
    Ok(eq.gruen_mul(&[sums[0], one + sums[0] + sums[1], sums[1]]))
}
