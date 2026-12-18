//! The cycle rounds shared by batch `memory.read`'s register and RAM read checks.
//!
//! Each member ends with the same `log_t` rounds at one cycle point. A
//! [`ReadCycles`] cell shares the split equality polynomial across column pairs
//! `(a, v)`. Opening a pair sums both initial rounds, the second as a quadratic
//! in the first challenge. Subsequent rounds bind every open pair once and
//! cache the sums for other members. The first pass binds two variables.
//!
//! A member whose columns nothing else reads opens them refilled: the cell
//! keeps the fill and runs it again over each input chunk of the first bound
//! pass, so the unbound pair is never stored.
//!
//! Members that do not share a cell each build their own and see no difference.

mod pairs;

use self::pairs::{bound_quads, quads, sum_pairs, Job};
use crate::error::BinaryJoltKernelError;
use crate::par::{piece_len, CycleChunks};
use crate::round::eq::{bind_eq, split_eq};
use crate::round::RoundError;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::GruenSplitEqPolynomial;
use jolt_sumcheck::SumcheckError;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
#[cfg(feature = "test-utils")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

const ZERO: F128 = F128::from_raw(0);
const UNIT: F128 = F128::from_raw(1);
#[cfg(feature = "test-utils")]
static BUILT: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
fn bind_pair([a, b]: [F128; 2], r: F128) -> F128 {
    a + r * (a + b)
}

/// `len` copies of `zero`, written across the pool. A block below glibc's
/// dynamic mmap threshold (up to 32 MiB) comes from the heap, where
/// `alloc_zeroed` clears it on the calling thread.
pub(crate) fn zeroed<T: Copy + Send + Sync>(len: usize, zero: T) -> Vec<T> {
    let mut values = Vec::with_capacity(len);
    values.par_extend(rayon::iter::repeat_n(zero, len));
    values
}

/// Zero initialization lets the opening skip stores to all-zero chunks.
fn column_pair(len: usize) -> [Vec<F128>; 2] {
    std::array::from_fn(|_| unsafe_allocate_zero_vec(len))
}

/// Writes chunk `chunk` of `[a, v]`, every entry, and returns the chunk's
/// change of `v`; see [`ReadCycles::open`].
type Fill<'a> = dyn Fn(usize, &mut [F128], &mut [F128]) -> F128 + Sync + 'a;

/// A fill the cell keeps and runs again in the first bound pass.
type Refill = dyn Fn(usize, &mut [F128], &mut [F128]) -> F128 + Send + Sync;

/// One member's cycle columns `[a, v]` and the spare pair that the first bound
/// pass writes into.
pub(crate) struct Columns {
    cycles: usize,
    /// Until the first bound pass, `live` is empty and each pass that reads
    /// `[a, v]` writes them a chunk at a time with this fill.
    refill: Option<Arc<Refill>>,
    live: [Vec<F128>; 2],
    spare: [Vec<F128>; 2],
    /// Sum `a1·v1` in every round, not only where the equality endpoint is singular.
    one: bool,
    unbound: Unbound,
    starts: Starts,
    second: Second,
}

/// How the fill writes `v` across chunks.
enum Starts {
    /// Each chunk's `v` is exact.
    Exact,
    /// Each chunk's `v` starts from zero, the fill returns its change across
    /// the chunk, and `v` starts the first chunk at this value.
    Accumulated(F128),
    /// After the opening, each opening chunk's `v` still lacks the value at
    /// the chunk's first entry; the first bound pass adds it.
    Pending { log_chunk: u32, values: Vec<Start> },
}

#[derive(Clone, Copy, Default)]
struct Start {
    value: F128,
    /// The common address factor when the local value column is identically zero.
    flat: Option<F128>,
}

/// The second cycle round, which the opening sums before its challenge is drawn.
enum Second {
    /// One cycle variable, or past the first bound pass.
    Absent,
    /// For each input quad `x = a[4m..4m + 4]`, `y = v[4m..4m + 4]`, the pair
    /// sums `[x0·y0, (x0 + x1)(y0 + y1), x1·y1]` of its low pair `(x0, x1)`, its
    /// summed pair `(x0 + x2, x1 + x3)` and its high pair `(x2, x3)`, weighted
    /// by the second round's equality table.
    Ahead([[F128; 3]; 3]),
    /// The first challenge, which the first bound pass applies with the second.
    Deferred(F128),
}

/// What happens to the unbound `a` when the first bound pass releases it.
enum Unbound {
    Dropped,
    Wanted,
    Kept(Vec<F128>),
}

/// The opening sums of consecutive chunks whose `v` starts from zero rather
/// than from the first chunk's start.
#[derive(Clone, Copy)]
struct Run {
    pairs: [[F128; 3]; 3],
    /// The weighted entries `Σ w·x_i` that a start `P` multiplies into the
    /// pair sums; see [`Columns::open`].
    entries: [F128; 4],
    /// The change of `v` across the run.
    change: F128,
}

impl Run {
    const EMPTY: Self = Self {
        pairs: [[ZERO; 3]; 3],
        entries: [ZERO; 4],
        change: ZERO,
    };

    /// The pair sums when `v` starts the run at `start`.
    fn at(&self, start: F128) -> [[F128; 3]; 3] {
        let mut pairs = self.pairs;
        pairs[0][0] += start * self.entries[0];
        pairs[0][2] += start * self.entries[1];
        pairs[2][0] += start * self.entries[2];
        pairs[2][2] += start * self.entries[3];
        pairs
    }

    /// This run followed by `next`.
    fn then(self, next: Self) -> Self {
        Self {
            pairs: add_pairs(self.pairs, next.at(self.change)),
            entries: std::array::from_fn(|i| self.entries[i] + next.entries[i]),
            change: self.change + next.change,
        }
    }
}

impl Columns {
    /// One entry per cycle, written by the fill that [`ReadCycles::open`]
    /// runs; the spare pair is allocated lazily on the first bound pass.
    pub(crate) fn new(cycles: usize) -> Self {
        Self {
            cycles,
            refill: None,
            live: [Vec::new(), Vec::new()],
            spare: [Vec::new(), Vec::new()],
            one: false,
            unbound: Unbound::Dropped,
            starts: Starts::Exact,
            second: Second::Absent,
        }
    }

    /// The fill writes each chunk's `v` from zero and returns its change; `v`
    /// starts at `init`. The opening sums and the first bound pass add each
    /// chunk's start, so no pass rewrites `v`.
    pub(crate) fn accumulating(mut self, init: F128) -> Self {
        self.starts = Starts::Accumulated(init);
        self
    }

    /// Sum `a1·v1` in every round.
    pub(crate) fn with_one(mut self) -> Self {
        self.one = true;
        self
    }

    /// Keep the unbound `a` for [`CycleSlot::close`].
    pub(crate) fn keeping_a(mut self) -> Self {
        self.unbound = Unbound::Wanted;
        self
    }

    /// The live `v` at `index` in the current round.
    pub(crate) fn value(&self, index: usize) -> F128 {
        let v = &self.live[1];
        match self.second {
            Second::Deferred(first) => {
                bind_pair([v[2 * index], v[2 * index + 1]], first) + self.start(2 * index)
            }
            Second::Absent | Second::Ahead(_) => v[index] + self.start(index),
        }
    }

    /// What the stored `v` at `index` lacks before the first bound pass.
    fn start(&self, index: usize) -> F128 {
        match &self.starts {
            Starts::Pending { log_chunk, values } => values[index >> log_chunk].value,
            Starts::Exact | Starts::Accumulated(_) => ZERO,
        }
    }

    /// `[a, v]` bound at the final challenge, from their remaining entries.
    fn finish(&self, r: F128) -> [F128; 2] {
        let [a, v] = self.live.each_ref().map(|column| match self.second {
            Second::Deferred(first) => bind_pair(
                [
                    bind_pair([column[0], column[1]], first),
                    bind_pair([column[2], column[3]], first),
                ],
                r,
            ),
            Second::Absent | Second::Ahead(_) => bind_pair([column[0], column[1]], r),
        });
        [a, v + self.start(0)]
    }

    /// The unbound `a` kept by [`Self::keeping_a`], or the live `a` when no pass
    /// has bound it.
    fn take_unbound_a(&mut self) -> Option<Vec<F128>> {
        match std::mem::replace(&mut self.unbound, Unbound::Dropped) {
            Unbound::Kept(a) => Some(a),
            Unbound::Wanted => Some(std::mem::take(&mut self.live[0])),
            Unbound::Dropped => None,
        }
    }

    /// Fills each chunk of `[a, v]` and, while it is in cache, sums it for the
    /// first two rounds; returns the first round's sums.
    ///
    /// The first round weighs pair `2m + b` by `eq(τ, b)` times the second
    /// round's weight of quad `m`, for `τ = point[1]`, so its sums are
    /// `(1 + τ)` times the low pairs' sums plus `τ` times the high pairs'.
    /// When `v` is accumulated, a chunk whose `v` lacks its start `P` sums
    /// `x0·y0` and `x1·y1` of a pair short by `P·x0` and `P·x1`, so the chunk
    /// also sums `Σ w·x_i`; `(x0 + x1)(y0 + y1)` is exact because `P + P = 0`.
    ///
    /// Refilled columns stay unwritten when the first bound pass will read
    /// them with step 4, which needs at least three cycle variables, and
    /// nothing keeps the unbound `a`; otherwise they are stored.
    fn open(
        &mut self,
        eq: &GruenSplitEqPolynomial<F128>,
        point: &[F128],
        chunks: CycleChunks,
        fill: &Fill<'_>,
    ) -> [F128; 3] {
        let (Some((low, high)), Some(&tau)) = (eq.remaining_tables_after(1), point.get(1)) else {
            return self.open_pair(eq, fill);
        };
        if chunks.len() < 8 || matches!(self.unbound, Unbound::Wanted) {
            self.refill = None;
        }
        let chunk_len = chunks.chunk_len();
        let blocks = chunk_len / (4 * low.len());
        let count = self.cycles / chunk_len;
        let per_piece = piece_len(count);
        let accumulated = matches!(self.starts, Starts::Accumulated(_));
        let low_sum: F128 = low.iter().copied().sum();
        // Each piece fills and sums its chunks in order, recording each chunk's
        // start relative to the piece's.
        let step = |run: Run,
                    (index, high): (usize, &[F128]),
                    (a, v): (&mut [F128], &mut [F128]),
                    start: &mut Start| {
            start.value = run.change;
            let change = fill(index, a, v);
            if accumulated && v[0] == ZERO && constant(v) && constant(a) {
                start.flat = Some(a[0]);
                return run.then(Run {
                    entries: [a[0] * low_sum * high.iter().copied().sum::<F128>(); 4],
                    change,
                    ..Run::EMPTY
                });
            }
            if !accumulated && constant(a) && constant(v) {
                let p = a[0] * v[0] * low_sum * high.iter().copied().sum::<F128>();
                let row = [p, ZERO, p];
                return run.then(Run {
                    pairs: [row, [ZERO; 3], row],
                    change,
                    ..Run::EMPTY
                });
            }
            let quads = a.as_chunks::<4>().0.iter().zip(v.as_chunks::<4>().0);
            let (pairs, entries) = if accumulated {
                sum_quads::<true>(low, high, quads)
            } else {
                sum_quads::<false>(low, high, quads)
            };
            run.then(Run {
                pairs,
                entries,
                change,
            })
        };
        let mut starts = vec![Start::default(); count];
        let pieces = high
            .par_chunks(per_piece * blocks)
            .zip(starts.par_chunks_mut(per_piece))
            .enumerate()
            .map(|(piece, (high, starts))| {
                ((piece * per_piece..).zip(high.chunks(blocks)), starts)
            });
        let runs: Vec<Run> = if self.refill.is_some() {
            let mut arena = unsafe_allocate_zero_vec(count.div_ceil(per_piece) * 2 * chunk_len);
            (pieces.zip(arena.par_chunks_mut(2 * chunk_len)))
                .map(|((chunks, starts), scratch)| {
                    let (a, v) = scratch.split_at_mut(chunk_len);
                    (chunks.zip(starts)).fold(Run::EMPTY, |run, (chunk, start)| {
                        step(run, chunk, (&mut *a, &mut *v), start)
                    })
                })
                .collect()
        } else {
            self.live = column_pair(self.cycles);
            let can_probe = accumulated && self.cycles >= 8;
            let [a, v] = &mut self.live;
            let columns = a
                .par_chunks_mut(per_piece * chunk_len)
                .zip(v.par_chunks_mut(per_piece * chunk_len));
            (pieces.zip(columns))
                .map(|((chunks, starts), (a, v))| {
                    // Flat RAM chunks need neither column until the first bind.
                    // A four-row domain closes without that bind.
                    let mut sparse = can_probe;
                    let [mut x, mut y] = column_pair(if can_probe { chunk_len } else { 0 });
                    let columns = a.chunks_mut(chunk_len).zip(v.chunks_mut(chunk_len));
                    (chunks.zip(columns).zip(starts)).fold(
                        Run::EMPTY,
                        |run, ((chunk, (a, v)), start)| {
                            let run = if sparse {
                                let next = step(run, chunk, (&mut x, &mut y), start);
                                if start.flat.is_none() {
                                    a.copy_from_slice(&x);
                                    v.copy_from_slice(&y);
                                }
                                next
                            } else {
                                step(run, chunk, (a, v), start)
                            };
                            sparse = can_probe && start.flat.is_some();
                            run
                        },
                    )
                })
                .collect()
        };
        let pairs = match self.starts {
            Starts::Accumulated(init) => {
                let offsets: Vec<F128> = (runs.iter())
                    .scan(init, |offset, run| {
                        let start = *offset;
                        *offset += run.change;
                        Some(start)
                    })
                    .collect();
                (starts.par_chunks_mut(per_piece))
                    .zip(&offsets)
                    .for_each(|(starts, &offset)| {
                        for start in starts {
                            start.value += offset;
                        }
                    });
                self.starts = Starts::Pending {
                    log_chunk: chunk_len.ilog2(),
                    values: starts,
                };
                runs.into_iter().fold(Run::EMPTY, Run::then).at(init)
            }
            Starts::Exact | Starts::Pending { .. } => {
                runs.into_iter().fold(Run::EMPTY, Run::then).pairs
            }
        };
        self.second = Second::Ahead(pairs);
        let [low, _, high] = pairs;
        std::array::from_fn(|k| (UNIT + tau) * low[k] + tau * high[k])
    }

    /// The opening of a domain of one pair, which has no second round.
    fn open_pair(&mut self, eq: &GruenSplitEqPolynomial<F128>, fill: &Fill<'_>) -> [F128; 3] {
        self.refill = None;
        self.live = column_pair(self.cycles);
        let [a, v] = &mut self.live;
        let _ = fill(0, a, v);
        if let Starts::Accumulated(init) = self.starts {
            for value in v.iter_mut() {
                *value += init;
            }
        }
        self.starts = Starts::Exact;
        let pairs =
            (a.as_chunks::<2>().0.iter().copied()).zip(v.as_chunks::<2>().0.iter().copied());
        sum_pairs::<true>(eq.e_in_current(), eq.e_out_current(), pairs)
    }

    /// The second round's sums at the first challenge `r`, which the first
    /// bound pass then applies.
    fn defer(&mut self, r: F128) -> Result<[F128; 3], SumcheckError<F128>> {
        let Second::Ahead(pairs) = self.second else {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "second cycle round",
            });
        };
        self.second = Second::Deferred(r);
        // A pair bound at `r` multiplies to `x0·y0 + r·(Σ sums) + r²·(x0 + x1)(y0 + y1)`.
        Ok(pairs.map(|[p0, p1, p2]| p0 + r * (p0 + p1 + p2) + r * r * p1))
    }

    /// The pending chunk starts, which the first bound pass adds to `v`.
    fn take_starts(&mut self) -> Option<(u32, Vec<Start>)> {
        match std::mem::replace(&mut self.starts, Starts::Exact) {
            Starts::Pending { log_chunk, values } => Some((log_chunk, values)),
            Starts::Exact | Starts::Accumulated(_) => None,
        }
    }

    /// The first challenge, when the opening left it to the first bound pass.
    fn take_first(&mut self) -> Option<F128> {
        match std::mem::replace(&mut self.second, Second::Absent) {
            Second::Deferred(first) => Some(first),
            Second::Absent | Second::Ahead(_) => None,
        }
    }

    fn release(&mut self, starts: Option<(u32, Vec<Start>)>, len: usize) {
        if matches!(self.unbound, Unbound::Wanted) {
            let mut a = std::mem::take(&mut self.spare[0]);
            // Release the unbound value pages before restoring flat selectors.
            self.spare[1] = Vec::new();
            if let Some((log, values)) = starts {
                a.par_chunks_mut(1 << log)
                    .zip(values)
                    .for_each(|(chunk, start)| {
                        if let Some(value) = start.flat {
                            chunk.fill(value);
                        }
                    });
            }
            self.unbound = Unbound::Kept(a);
        }
        for spare in &mut self.spare {
            if spare.capacity() > len.saturating_mul(2) {
                *spare = Vec::new();
            }
        }
    }
}

fn constant(values: &[F128]) -> bool {
    let words = F128::as_raw_slice(values);
    words[1..] == words[..words.len() - 1]
}

/// The weighted pair sums of [`Second::Ahead`] over consecutive blocks of
/// `4·low.len()` entries, one block per `high` weight, and with `A` also
/// `Σ w·x_i` for each position `i` of a quad.
///
/// For quads with constant `y = [c, c, c, c]`, `(p + q)(c + c) == 0` and
/// `(y0 + y2, y1 + y3) == (0, 0)` in characteristic 2, so consecutive runs
/// sharing `c` coalesce into four `Σ w·x_i` sums (and constant-`x` runs
/// coalesce into one XOR of `weight`), preserving port writes, protection,
/// and `address == 0` weights exactly.
struct QuadRun {
    active: bool,
    y: F128,
    entries: [F128Accumulator; 4],
    x: F128,
    w: F128,
    flat: F128,
}

impl QuadRun {
    fn new() -> Self {
        Self {
            active: false,
            y: ZERO,
            entries: [F128Accumulator::default(); 4],
            x: ZERO,
            w: ZERO,
            flat: ZERO,
        }
    }

    fn flush(&mut self, inner: &mut [[F128Accumulator; 3]; 3], inner_entries: &mut [F128; 4]) {
        if !self.active {
            return;
        }
        let wa = self.flat
            + if self.w != ZERO && self.x != ZERO {
                self.w * self.x
            } else {
                ZERO
            };
        let reduced = std::array::from_fn::<F128, 4, _>(|i| self.entries[i].reduce() + wa);
        for (sum, value) in inner_entries.iter_mut().zip(reduced) {
            *sum += value;
        }
        if self.y != ZERO {
            inner[0][0].fmadd(self.y, reduced[0]);
            inner[0][2].fmadd(self.y, reduced[1]);
            inner[2][0].fmadd(self.y, reduced[2]);
            inner[2][2].fmadd(self.y, reduced[3]);
        }
        self.active = false;
        self.entries = [F128Accumulator::default(); 4];
        self.w = ZERO;
        self.flat = ZERO;
    }
}

fn sum_quads<'a, const A: bool>(
    low: &[F128],
    high: &[F128],
    mut quads: impl Iterator<Item = (&'a [F128; 4], &'a [F128; 4])>,
) -> ([[F128; 3]; 3], [F128; 4]) {
    let mut totals = [[F128Accumulator::default(); 3]; 3];
    let mut entries = [F128Accumulator::default(); 4];
    for &outer in high {
        let mut inner = [[F128Accumulator::default(); 3]; 3];
        let mut inner_entries = [ZERO; 4];
        let mut run = QuadRun::new();
        for ((x, y), &weight) in quads.by_ref().take(low.len()).zip(low) {
            if A {
                let c = y[0];
                if c == y[1] && c == y[2] && c == y[3] {
                    if run.active && run.y != c {
                        run.flush(&mut inner, &mut inner_entries);
                    }
                    run.y = c;
                    run.active = true;
                    let a = x[0];
                    if a == x[1] && a == x[2] && a == x[3] {
                        if run.w == ZERO {
                            run.x = a;
                            run.w = weight;
                        } else if run.x == a {
                            run.w += weight;
                        } else {
                            run.flat += run.w * run.x;
                            run.x = a;
                            run.w = weight;
                        }
                    } else {
                        for (sum, &entry) in run.entries.iter_mut().zip(x) {
                            sum.fmadd(weight, entry);
                        }
                    }
                    continue;
                }
                run.flush(&mut inner, &mut inner_entries);
            }
            // The same four weighted entries supply all nine pair products
            // and the correction for an accumulated chunk's starting value.
            let x = x.map(|entry| weight * entry);
            let pairs = [
                ([x[0], x[1]], [y[0], y[1]]),
                ([x[0] + x[2], x[1] + x[3]], [y[0] + y[2], y[1] + y[3]]),
                ([x[2], x[3]], [y[2], y[3]]),
            ];
            for (sums, ([p, q], [s, t])) in inner.iter_mut().zip(pairs) {
                sums[0].fmadd(p, s);
                sums[1].fmadd(p + q, s + t);
                sums[2].fmadd(q, t);
            }
            if A {
                for (sum, entry) in inner_entries.iter_mut().zip(x) {
                    *sum += entry;
                }
            }
        }
        if A {
            run.flush(&mut inner, &mut inner_entries);
        }
        for (total, sums) in totals.iter_mut().zip(inner) {
            for (total, sum) in total.iter_mut().zip(sums) {
                total.fmadd(outer, sum.reduce());
            }
        }
        if A {
            for (total, sum) in entries.iter_mut().zip(inner_entries) {
                total.fmadd(outer, sum);
            }
        }
    }
    (
        totals.map(|sums| sums.map(Accumulator::reduce)),
        entries.map(Accumulator::reduce),
    )
}

fn add(a: [F128; 3], b: [F128; 3]) -> [F128; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn add_pairs(a: [[F128; 3]; 3], b: [[F128; 3]; 3]) -> [[F128; 3]; 3] {
    [add(a[0], b[0]), add(a[1], b[1]), add(a[2], b[2])]
}

fn singular(eq: &GruenSplitEqPolynomial<F128>) -> bool {
    eq.round()
        .is_some_and(|round| round.linear_evals().1 == ZERO)
}

const UNOPENED: SumcheckError<F128> = SumcheckError::MissingEvaluationSource {
    kind: "unopened cycle cell",
};

struct Shared {
    point: Vec<F128>,
    log_t: usize,
    eq: Option<GruenSplitEqPolynomial<F128>>,
    slots: Vec<Option<Columns>>,
    sums: Vec<[F128; 3]>,
    /// Cycle variables bound so far, and the challenge that bound the last one.
    bound: usize,
    last: Option<F128>,
}

impl Shared {
    fn eq(&self) -> Result<&GruenSplitEqPolynomial<F128>, SumcheckError<F128>> {
        self.eq.as_ref().ok_or(UNOPENED)
    }

    /// Moves every open pair to the next round at `r`: the second round reads
    /// the opening's sums, and a later round binds each pair into its spare
    /// pair and swaps them.
    fn bind(&mut self, r: F128) -> Result<(), SumcheckError<F128>> {
        let eq = self.eq.as_mut().ok_or(UNOPENED)?;
        bind_eq(eq, r)?;
        let round = self.bound + 1;
        let open = self.slots.iter_mut().zip(&mut self.sums);
        if round == 1 {
            for (columns, total) in open {
                if let Some(columns) = columns {
                    *total = columns.defer(r)?;
                }
            }
        } else {
            let chunks =
                CycleChunks::new(self.log_t, round).map_err(BinaryJoltKernelError::from)?;
            let one = singular(eq);
            let low = eq.e_in_current();
            let high = eq.e_out_current();
            let low_sum: F128 = low.iter().copied().sum();
            for (columns, total) in open {
                let Some(columns) = columns else { continue };
                let starts = columns.take_starts();
                let first = columns.take_first();
                let refill = columns.refill.take();
                // Input entries per output entry.
                let step = if first.is_some() { 4 } else { 2 };
                // The first RAM bind covers one opening chunk, so its start
                // is constant across all the pairs in this job.
                let chunk_len = starts
                    .as_ref()
                    .map_or(chunks.chunk_len(), |(log, _)| (1usize << log) / step);
                let blocks = chunk_len / (2 * low.len());
                let input = step * chunk_len;
                let len = match refill {
                    Some(_) => columns.cycles,
                    None => columns.live[0].len(),
                } / step;
                for spare in &mut columns.spare {
                    if spare.len() < len {
                        *spare = unsafe_allocate_zero_vec(len);
                    }
                    spare.truncate(len);
                }
                let [a, v] = &columns.live;
                let [out_a, out_v] = &mut columns.spare;
                let one = columns.one || one;
                let bind_chunk = |index: usize,
                                  a: &[F128],
                                  v: &[F128],
                                  out_a: &mut [F128],
                                  out_v: &mut [F128],
                                  high: &[F128]| {
                    let start = starts.as_ref().map(|(_, values)| values[index]);
                    let flat = match start {
                        Some(start) => start.flat.map(|a| (a, start.value)),
                        None if constant(a) && constant(v) => Some((a[0], v[0])),
                        None => None,
                    };
                    if let Some((a, v)) = flat {
                        out_a.fill(a);
                        out_v.fill(v);
                        let p = a * v * low_sum * high.iter().copied().sum::<F128>();
                        return [p, ZERO, if one { p } else { ZERO }];
                    }
                    let job = Job { out_a, out_v };
                    let start = start.map_or(ZERO, |start| start.value);
                    if let Some(first) = first {
                        let pairs = bound_quads(a, first).zip(bound_quads(v, first));
                        if one {
                            job.run::<true>(pairs, low, high, r, start)
                        } else {
                            job.run::<false>(pairs, low, high, r, start)
                        }
                    } else {
                        let pairs = quads(a).zip(quads(v));
                        if one {
                            job.run::<true>(pairs, low, high, r, start)
                        } else {
                            job.run::<false>(pairs, low, high, r, start)
                        }
                    }
                };
                *total = match &refill {
                    None => a
                        .par_chunks(input)
                        .zip(v.par_chunks(input))
                        .zip(out_a.par_chunks_mut(chunk_len))
                        .zip(out_v.par_chunks_mut(chunk_len))
                        .zip(high.par_chunks(blocks))
                        .enumerate()
                        .map(|(index, ((((a, v), out_a), out_v), high))| {
                            bind_chunk(index, a, v, out_a, out_v, high)
                        })
                        .reduce(|| [ZERO; 3], add),
                    // The pass reruns the fill over the opening chunks of each
                    // input chunk, a whole number of them since `step·chunk_len`
                    // and the opening chunk length are powers of two and the
                    // first is at least the second.
                    Some(fill) => {
                        let opening = CycleChunks::new(self.log_t, 0)
                            .map_err(BinaryJoltKernelError::from)?
                            .chunk_len();
                        let count = len / chunk_len;
                        let per_piece = piece_len(count);
                        let mut arena =
                            unsafe_allocate_zero_vec(count.div_ceil(per_piece) * 2 * input);
                        out_a
                            .par_chunks_mut(per_piece * chunk_len)
                            .zip(out_v.par_chunks_mut(per_piece * chunk_len))
                            .zip(high.par_chunks(per_piece * blocks))
                            .zip(arena.par_chunks_mut(2 * input))
                            .enumerate()
                            .map(|(piece, (((out_a, out_v), high), scratch))| {
                                let (scratch_a, scratch_v) = scratch.split_at_mut(input);
                                let chunks = (out_a.chunks_mut(chunk_len))
                                    .zip(out_v.chunks_mut(chunk_len))
                                    .zip(high.chunks(blocks));
                                let mut sums = [ZERO; 3];
                                for (index, ((out_a, out_v), high)) in
                                    (piece * per_piece..).zip(chunks)
                                {
                                    let opened = (scratch_a.chunks_mut(opening))
                                        .zip(scratch_v.chunks_mut(opening));
                                    for (chunk, (a, v)) in (index * input / opening..).zip(opened) {
                                        let _ = fill(chunk, a, v);
                                    }
                                    let chunk =
                                        bind_chunk(index, scratch_a, scratch_v, out_a, out_v, high);
                                    sums = add(sums, chunk);
                                }
                                sums
                            })
                            .reduce(|| [ZERO; 3], add)
                    }
                };
                drop(refill);
                std::mem::swap(&mut columns.live, &mut columns.spare);
                columns.release(starts, len);
            }
        }
        self.bound = round;
        self.last = Some(r);
        Ok(())
    }
}

/// The equality polynomial and column pairs of the cycle rounds of the members
/// that share one cycle point. Cloning shares the cell.
#[derive(Clone)]
pub struct ReadCycles(Arc<Mutex<Shared>>);

impl ReadCycles {
    /// A cell for the low-first cycle point `point`; rejects an empty point.
    pub fn new(point: &[F128]) -> Result<Self, RoundError> {
        if point.is_empty() {
            return Err(RoundError::EmptyPoint);
        }
        #[cfg(feature = "test-utils")]
        let _ = BUILT.fetch_add(1, Ordering::Relaxed);
        Ok(Self(Arc::new(Mutex::new(Shared {
            point: point.to_vec(),
            log_t: point.len(),
            eq: None,
            slots: Vec::new(),
            sums: Vec::new(),
            bound: 0,
            last: None,
        }))))
    }

    /// This cell for a member at the cycle point `point` whose rounds have not
    /// begun, or `None` when the cell is at another point or has bound a round.
    pub(crate) fn admit(self, point: &[F128]) -> Option<Self> {
        let admitted = self
            .lock()
            .is_ok_and(|shared| shared.point == point && shared.bound == 0);
        admitted.then_some(self)
    }

    /// Cells built so far in this process.
    #[cfg(feature = "test-utils")]
    pub fn built() -> usize {
        BUILT.load(Ordering::Relaxed)
    }

    /// Opens `columns` here, or in a private cell when this one has already
    /// bound a round, calling `fill(chunk, a, v)` for each chunk of
    /// `CycleChunks::new(log_t, 0)` to write its entries. The fill returns the
    /// chunk's change of `v`, which only [`Columns::accumulating`] reads. The
    /// slot's round `0` reads the opening sums.
    pub(crate) fn open(
        &self,
        columns: Columns,
        fill: impl Fn(usize, &mut [F128], &mut [F128]) -> F128 + Sync,
    ) -> Result<CycleSlot, SumcheckError<F128>> {
        self.open_with(columns, &fill)
    }

    /// [`Self::open`] for a member that never reads [`Columns::value`]: the
    /// cell keeps `fill` and runs it again in the first bound pass instead of
    /// storing `cycles` entries of `[a, v]`.
    pub(crate) fn open_refilled(
        &self,
        cycles: usize,
        fill: impl Fn(usize, &mut [F128], &mut [F128]) -> F128 + Send + Sync + 'static,
    ) -> Result<CycleSlot, SumcheckError<F128>> {
        let fill: Arc<Refill> = Arc::new(fill);
        let mut columns = Columns::new(cycles);
        columns.refill = Some(Arc::clone(&fill));
        self.open_with(columns, &*fill)
    }

    fn open_with(
        &self,
        mut columns: Columns,
        fill: &Fill<'_>,
    ) -> Result<CycleSlot, SumcheckError<F128>> {
        let mut shared = self.lock()?;
        if shared.bound != 0 {
            let private = Self::new(&shared.point)?;
            drop(shared);
            return private.open_with(columns, fill);
        }
        if shared.eq.is_none() {
            shared.eq = Some(split_eq(&shared.point, None)?);
        }
        let chunks = CycleChunks::new(shared.log_t, 0).map_err(BinaryJoltKernelError::from)?;
        let sums = columns.open(shared.eq()?, &shared.point, chunks, fill);
        let slot = shared.slots.len();
        shared.slots.push(Some(columns));
        shared.sums.push(sums);
        drop(shared);
        Ok(CycleSlot {
            cell: self.clone(),
            slot,
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, Shared>, SumcheckError<F128>> {
        self.0
            .lock()
            .map_err(|_| SumcheckError::MissingEvaluationSource {
                kind: "shared cycle state",
            })
    }
}

/// A member's column pair in a [`ReadCycles`] cell.
pub(crate) struct CycleSlot {
    cell: ReadCycles,
    slot: usize,
}

impl CycleSlot {
    /// Calls `form` with the equality polynomial, this member's live columns and
    /// their sums after cycle round `round`. Round `0` is the opening round; a
    /// later round binds the cell at `r` unless another member already did.
    pub(crate) fn round<T>(
        &self,
        round: usize,
        r: Option<F128>,
        form: impl FnOnce(&GruenSplitEqPolynomial<F128>, &Columns, [F128; 3]) -> T,
    ) -> Result<T, SumcheckError<F128>> {
        let mut shared = self.cell.lock()?;
        match r {
            Some(r) if shared.bound + 1 == round => shared.bind(r)?,
            Some(r) if shared.bound == round && shared.last == Some(r) => {}
            None if shared.bound == 0 && round == 0 => {}
            _ => {
                return Err(SumcheckError::WrongNumberOfRounds {
                    expected: shared.bound,
                    got: round,
                })
            }
        }
        let columns =
            shared.slots[self.slot]
                .as_ref()
                .ok_or(SumcheckError::MissingEvaluationSource {
                    kind: "closed cycle slot",
                })?;
        Ok(form(shared.eq()?, columns, shared.sums[self.slot]))
    }

    /// Removes this member's columns from the cell and binds them at the final
    /// challenge `r`.
    pub(crate) fn close(self, r: F128) -> Result<Closed, SumcheckError<F128>> {
        let mut columns = self.cell.lock()?.slots[self.slot].take().ok_or(
            SumcheckError::MissingEvaluationSource {
                kind: "closed cycle slot",
            },
        )?;
        let closed = Closed {
            values: columns.finish(r),
            unbound_a: columns.take_unbound_a(),
        };
        drop(columns);
        Ok(closed)
    }
}

/// A closed slot: `[a, v]` at the final challenge, and the unbound `a` when kept.
pub(crate) struct Closed {
    pub(crate) values: [F128; 2],
    pub(crate) unbound_a: Option<Vec<F128>>,
}

#[cfg(test)]
mod tests {
    use super::{Columns, ReadCycles, ZERO};
    use crate::par::CycleChunks;
    use jolt_field::F128;
    use std::error::Error;

    // keep: (c) flat RAM chunks retain their unbound selectors across the deferred first bind
    #[test]
    fn flat_selectors_survive_close() -> Result<(), Box<dyn Error>> {
        let r = F128::from_raw(23);
        for log in [2, 3, 14] {
            let chunks = CycleChunks::new(log, 0)?;
            let cell = ReadCycles::new(&vec![r; log])?;
            let columns = Columns::new(chunks.len()).keeping_a().accumulating(r);
            let selector = |chunk: usize| F128::from_raw(chunk as u128 + 7);
            let slot = cell.open(columns, |chunk, a, v| {
                a.fill(selector(chunk));
                v.fill(ZERO);
                ZERO
            })?;
            for round in 0..log {
                slot.round(round, (round > 0).then_some(r), |_, _, _| ())?;
            }
            let closed = slot.close(r)?;
            assert_eq!(closed.values[1], r);
            let expected: Vec<_> = (0..chunks.len())
                .map(|i| selector(i / chunks.chunk_len()))
                .collect();
            assert_eq!(closed.unbound_a, Some(expected));
        }
        Ok(())
    }
}
