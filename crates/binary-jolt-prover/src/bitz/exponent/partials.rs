//! The integer side of BitZ: every level's partials `T_j = sum_i lift(a_i)
//! x_ij` and the bit tables they become. No transcript.

use super::{store::PartialStore, BitzProveError};
use binary_jolt_arith::fill_subset_sums_with;
use binary_jolt_integer::ProofPrime;
use binary_jolt_kernels::product_tree::{live_columns, window};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion};
use binary_jolt_verifier::bitz::{
    auxiliary::AuxSource,
    exponent::PublicInput,
    plan::{Level, Levels},
    tensor::CoefficientTensor,
};
use rayon::prelude::*;
use std::sync::Arc;

/// Rows summed per table lookup.
const WINDOW_LOG: u32 = 3;

/// The input bits, nonterminal tables in their final committed rows, and disclosed terminal
/// partials. Table zero is the input; table `k + 1` contains level `k`'s partial bits.
pub struct BitzWitness<'x> {
    input: &'x [u64],
    store: PartialStore,
    table_live_words: Vec<usize>,
}

impl<'x> BitzWitness<'x> {
    /// Computes the exact integer partials in the auxiliary source's final rows and checks
    /// the terminal target. Construction finishes before any row allocation is shared.
    ///
    /// Derive `source` with [`AuxSource::new`] from `input.levels` and the public planner's
    /// `schedule.aux`. Pass `None` for a schedule with no auxiliary source. The constructor
    /// rejects mismatched source geometry; [`Self::rows`] shares the completed allocation
    /// with the auxiliary commitment.
    pub fn new_with_source(
        input: &PublicInput<'_, '_>,
        bits: &'x [u64],
        source: Option<&AuxSource>,
    ) -> Result<Self, BitzProveError> {
        let tensors = input.level_tensors()?;
        check_bits(input.levels, bits)?;
        let mut store = PartialStore::new(input.levels, source)?;
        let mut live_words = nonzero_prefix_len(bits);
        let mut table_live_words = Vec::with_capacity(input.levels.len());
        for (index, (level, tensor)) in input.levels.as_slice().iter().zip(&tensors).enumerate() {
            table_live_words.push(live_words);
            if level.is_terminal() {
                let (table, partials) = store.terminal_io(bits)?;
                let _ = level_partials(
                    &input.prime,
                    tensor,
                    *level,
                    &table[..live_words],
                    PartialOutput::Terminal(&mut *partials),
                );
                input.check_target(*level, tensor, partials)?;
            } else {
                let (table, words) = store.nonterminal_io(index, bits)?;
                let live = level_partials(
                    &input.prime,
                    tensor,
                    *level,
                    &table[..live_words],
                    PartialOutput::Words(words),
                );
                live_words = nonzero_prefix_len(&words[..2 * live]);
            }
        }
        Ok(Self {
            input: bits,
            store,
            table_live_words,
        })
    }

    /// Computes a witness for a fixed test or benchmark schedule using its planned source.
    #[cfg(feature = "test-utils")]
    pub fn new(input: &PublicInput<'_, '_>, bits: &'x [u64]) -> Result<Self, BitzProveError> {
        let root = AuxRoot::planned(input.levels, &BitzVersion::DEFAULT)?;
        let source = AuxSource::new(input.levels, root.as_ref())?;
        Self::new_with_source(input, bits, source.as_ref())
    }

    /// Checks supplied table shapes without checking or recomputing their arithmetic values.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn supplied_with_source(
        levels: &Levels,
        bits: &'x [u64],
        partials: Vec<Vec<u128>>,
        source: Option<&AuxSource>,
    ) -> Result<Self, BitzProveError> {
        check_bits(levels, bits)?;
        let store = PartialStore::supplied(levels, source, partials)?;
        let table_live_words = std::iter::once(bits.len())
            .chain(levels.as_slice().iter().map(|level| 2 * level.columns()))
            .take(levels.len())
            .collect();
        Ok(Self {
            input: bits,
            store,
            table_live_words,
        })
    }

    /// The bit table level `index` reads.
    pub fn table(&self, index: usize) -> Option<&[u64]> {
        match index.checked_sub(1) {
            None => Some(self.input),
            Some(previous) => self.store.table(previous),
        }
    }

    /// Only the product trees omit the zero suffix. Commitments and split
    /// evaluations still use the original tables at their full lengths.
    pub(super) fn live_table(&self, index: usize) -> Option<&[u64]> {
        self.table(index)?.get(..*self.table_live_words.get(index)?)
    }

    /// The disclosed partials of the terminal level; empty for an absent family.
    pub fn terminal_partials(&self) -> &[u128] {
        self.store.terminal()
    }

    /// Shares the completed rows with the auxiliary commitment without copying their words.
    pub fn rows(&self) -> Option<Arc<[[u64; 4]]>> {
        self.store.rows().map(Arc::clone)
    }

    pub(crate) fn into_terminal_partials(self) -> Vec<u128> {
        self.store.into_terminal()
    }
}

fn nonzero_prefix_len(words: &[u64]) -> usize {
    words
        .iter()
        .rposition(|&word| word != 0)
        .map_or(0, |i| i + 1)
}

fn check_bits(levels: &Levels, bits: &[u64]) -> Result<(), BitzProveError> {
    if let Some(first) = levels.first() {
        let Some(expected) = 1usize
            .checked_shl(u32::from(first.n()))
            .map(|total| total.div_ceil(64))
        else {
            return Err(BitzProveError::Bits {
                expected: usize::MAX,
                got: bits.len(),
            });
        };
        if bits.len() > expected {
            return Err(BitzProveError::Bits {
                expected,
                got: bits.len(),
            });
        }
    }
    Ok(())
}

enum PartialOutput<'a> {
    Words(&'a mut [u64]),
    Terminal(&'a mut [u128]),
}

/// `T_j` by window lookups: each run of `2^w` rows gets a table of its subset
/// sums of lifts, shared by every column. Exact, since `R q < 2^128`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "stores each exact u128 partial as low and high 64-bit words"
)]
fn level_partials<'q>(
    prime: &ProofPrime<'q>,
    tensor: &CoefficientTensor<'q>,
    level: Level,
    bits: &[u64],
    output: PartialOutput<'_>,
) -> usize {
    let row_log = u32::from(level.r());
    let live = live_columns(bits.len(), row_log, level.columns());
    if live == 0 {
        return 0;
    }
    let window_log = WINDOW_LOG.min(row_log);
    let width = 1usize << window_log;
    let lifts = tensor
        .table(prime, 0..row_log as usize)
        .into_iter()
        .map(|row| prime.to_canonical(row))
        .collect::<Vec<_>>();
    let entries = 1 << width;
    let mut tables = vec![0; (lifts.len() / width) * entries];
    tables
        .par_chunks_exact_mut(entries)
        .zip(lifts.par_chunks_exact(width))
        .with_min_len(16)
        .for_each(|(table, lifts)| fill_subset_sums_with(table, lifts, 0, u128::wrapping_add));
    // For full words, keep eight byte tables hot while summing a tile of
    // columns. Only the final live column can be missing source words.
    const TILE: usize = 256;
    let sum = |tile: usize, sums: &mut [u128]| {
        let first = tile * TILE;
        if row_log >= 6 {
            let stride = 1 << (row_log - 6);
            let tables = tables.as_chunks::<256>().0;
            for (index, lookups) in tables.as_chunks::<8>().0.iter().enumerate() {
                for (value, &word) in sums
                    .iter_mut()
                    .zip(bits.iter().skip(first * stride + index).step_by(stride))
                {
                    if word <= u64::from(u8::MAX) {
                        *value = value.wrapping_add(lookups[0][word as usize]);
                    } else {
                        let chunk = lookups
                            .iter()
                            .zip(word.to_le_bytes())
                            .map(|(lookup, byte)| lookup[usize::from(byte)])
                            .fold(0u128, u128::wrapping_add);
                        *value = value.wrapping_add(chunk);
                    }
                }
            }
        } else {
            for (offset, value) in sums.iter_mut().enumerate() {
                *value = tables
                    .chunks_exact(1 << width)
                    .enumerate()
                    .map(|(group, table)| {
                        let start = (group << window_log) + ((first + offset) << row_log);
                        table[window(bits, start, 1 << window_log)]
                    })
                    .fold(0u128, u128::wrapping_add);
            }
        }
    };
    match output {
        PartialOutput::Words(words) => {
            words[..2 * live]
                .par_chunks_mut(2 * TILE)
                .enumerate()
                .for_each(|(tile, words)| {
                    let mut sums = [0u128; TILE];
                    sum(tile, &mut sums[..words.len() / 2]);
                    for (out, value) in words.as_chunks_mut::<2>().0.iter_mut().zip(sums) {
                        *out = [value as u64, (value >> 64) as u64];
                    }
                });
        }
        PartialOutput::Terminal(partials) => partials[..live]
            .par_chunks_mut(TILE)
            .enumerate()
            .for_each(|(tile, values)| {
                values.fill(0);
                sum(tile, values);
            }),
    }
    live
}
