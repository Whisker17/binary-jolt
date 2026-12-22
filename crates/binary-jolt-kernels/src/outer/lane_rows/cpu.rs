//! The host lane backend. The row rounds are the position passes of
//! [`crate::outer::f2`] over one lane group. The cycle rounds never hold
//! trace-sized field tables: the first cycle round sums the packed words
//! lifted at the row point, and the first cycle bind writes the `T / 2` bound
//! tables straight from the words, with the challenge folded into a second
//! lift so that a regular pair costs two lifts per table and no product.

use super::{LaneHandoff, LaneTables, IRREGULAR, LANE_ROW_VARIABLES, LESS_THAN, RIGHT_KEY_BIT};
use crate::outer::f2::{CpuLanes, DenseReady, Geometry, OuterError, PositionRecipe};
use crate::residency::Residency;
use crate::round::outer::{Banks, DenseRound, OuterDense, OuterRequest, TerminalBind};
use crate::round::{
    bind_reduce, bind_sum, merge, residual_pair, terminal, DenseBankLayout, RoundBackend,
    RoundScopeError,
};
use crate::source::LaneBlockError;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::GruenSplitEqPolynomial;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::convert::Infallible;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// Eight-byte subset-sum lift table fitting in 32 KiB L1D, skipping the upper
/// 32 bits when they are zero. Heap-backed to keep worker stacks small.
struct FastLift(Box<[[F128; 256]; 8]>);

impl FastLift {
    #[expect(
        clippy::expect_used,
        reason = "vec of length 8 converts infallibly to Box<[[F128; 256]; 8]>"
    )]
    fn new(weights: &[F128; 64]) -> Self {
        let mut tables: Box<[[F128; 256]; 8]> = vec![[ZERO; 256]; 8]
            .into_boxed_slice()
            .try_into()
            .expect("8 byte tables");
        for (byte, table) in tables.iter_mut().enumerate() {
            for bit in 0..8 {
                let w = weights[8 * byte + bit];
                let step = 1 << bit;
                for i in 0..step {
                    table[step + i] = table[i] + w;
                }
            }
        }
        Self(tables)
    }

    #[inline(always)]
    fn eval(&self, word: u64) -> F128 {
        if word == 0 {
            return ZERO;
        }
        let lo = word as u32;
        let mut acc = self.0[0][(lo & 0xff) as usize]
            + self.0[1][((lo >> 8) & 0xff) as usize]
            + self.0[2][((lo >> 16) & 0xff) as usize]
            + self.0[3][(lo >> 24) as usize];
        let hi = (word >> 32) as u32;
        if hi != 0 {
            acc += self.0[4][(hi & 0xff) as usize]
                + self.0[5][((hi >> 8) & 0xff) as usize]
                + self.0[6][((hi >> 16) & 0xff) as usize]
                + self.0[7][(hi >> 24) as usize];
        }
        acc
    }
}

enum SecondCycle {
    Absent,
    Ahead([[F128; 3]; 3]),
    Deferred(F128),
}

/// The host lane backend: host buffers, with the cycle rounds' tables
/// deferred to the first cycle bind.
pub struct CpuLane;

impl Residency for CpuLane {
    type Context = ();
    type Error = Infallible;
    type Buffer<T: Send + Sync + 'static> = Vec<T>;

    fn from_host<T: Send + Sync + 'static>(
        _context: &(),
        values: Vec<T>,
    ) -> Result<Vec<T>, Infallible> {
        Ok(values)
    }

    fn into_host<T: Send + Sync + 'static>(
        _context: &(),
        buffer: Vec<T>,
    ) -> Result<Vec<T>, Infallible> {
        Ok(buffer)
    }

    fn len<T: Send + Sync + 'static>(buffer: &Vec<T>) -> usize {
        buffer.len()
    }
}

impl RoundBackend for CpuLane {
    type Field = Vec<F128>;

    #[inline]
    fn scope<T, H: RoundScopeError<Infallible>>(
        _context: &(),
        call: impl FnOnce() -> Result<T, H>,
    ) -> Result<T, H> {
        call()
    }
}

/// Packed regular cycles and the flags of every cycle.
pub struct CpuLaneTables {
    lanes: CpuLanes,
    flags: Vec<u8>,
}

/// The lanes at the bound row point until the first cycle bind: every
/// cycle's value is its words lifted at `eq(rho, ·)` plus its flags' `θ⁴`
/// row-0 terms, or its patch when it is irregular.
pub struct PackedCycles {
    words: Vec<[u64; 3]>,
    flags: Vec<u8>,
    weights: [F128; 64],
    lift: FastLift,
    row_zero: F128,
    patches: Vec<(usize, [F128; 3])>,
    second: SecondCycle,
}

/// The patches from some cycle on, read in increasing cycle order.
struct PatchCursor<'a> {
    rest: &'a [(usize, [F128; 3])],
}

impl<'a> PatchCursor<'a> {
    fn new(patches: &'a [(usize, [F128; 3])], from: usize) -> Self {
        let start = patches.partition_point(|&(cycle, _)| cycle < from);
        Self {
            rest: &patches[start..],
        }
    }

    /// The patch of `cycle`, which is at least every cycle read before.
    #[inline]
    fn at(&mut self, cycle: usize) -> [F128; 3] {
        let passed = self.rest.iter().take_while(|&&(at, _)| at < cycle).count();
        self.rest = &self.rest[passed..];
        match self.rest.first() {
            Some(&(at, values)) if at == cycle => values,
            _ => [ZERO; 3],
        }
    }
}

impl PackedCycles {
    /// `[A, B′, C″]` of `cycle`, whose words and flags are `word` and `flag`.
    #[inline]
    fn value(
        &self,
        patches: &mut PatchCursor<'_>,
        cycle: usize,
        word: [u64; 3],
        flag: u8,
    ) -> [F128; 3] {
        if flag & IRREGULAR != 0 {
            // `from_words` sorts the irregular cycles and `validate_inputs`
            // pins exactly one patch per irregular flag.
            return patches.at(cycle);
        }
        let [a, b, c] = word;
        let (a, mut b, mut c) = (self.lift.eval(a), self.lift.eval(b), self.lift.eval(c));
        if flag & RIGHT_KEY_BIT != 0 {
            b += self.row_zero;
        }
        if flag & LESS_THAN != 0 {
            c += self.row_zero;
        }
        [a, b, c]
    }

    /// The pair `(cycle, cycle + 1)` as the residual reads it: entry `i` of
    /// table `t` is table `t` at `cycle + i`.
    #[inline]
    fn pair(
        &self,
        patches: &mut PatchCursor<'_>,
        cycle: usize,
        words: &[[u64; 3]; 2],
        flags: &[u8; 2],
    ) -> [[F128; 2]; 3] {
        let low = self.value(patches, cycle, words[0], flags[0]);
        let high = self.value(patches, cycle + 1, words[1], flags[1]);
        std::array::from_fn(|table| [low[table], high[table]])
    }

    /// Fused pass for the first two cycle rounds over input quads `(4m..4m+4)`:
    /// returns `[low_pair, diff_pair, high_pair]` sums `[q(0), q_inf, q(1)]`
    /// weighted by `eq.remaining_tables_after(1)`.
    fn first_round_ahead(&self, lo: &[F128], hi: &[F128]) -> [[F128; 3]; 3] {
        let block = 4 * lo.len();
        let totals = self
            .words
            .par_chunks(block)
            .zip(self.flags.par_chunks(block))
            .zip(hi.par_iter())
            .enumerate()
            .map(|(index, ((words, flags), &hi))| {
                let mut patches = PatchCursor::new(&self.patches, index * block);
                let mut inner = [[F128Accumulator::default(); 3]; 3];
                for (quad, ((words, flags), &weight)) in words
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(flags.as_chunks::<4>().0)
                    .zip(lo)
                    .enumerate()
                {
                    if (flags[0] | flags[1] | flags[2] | flags[3]) == 0
                        && words[0] == [0; 3]
                        && words[1] == [0; 3]
                        && words[2] == [0; 3]
                        && words[3] == [0; 3]
                    {
                        continue;
                    }
                    let base = index * block + 4 * quad;
                    let [a0, b0, c0] = self.value(&mut patches, base, words[0], flags[0]);
                    let [a1, b1, c1] = self.value(&mut patches, base + 1, words[1], flags[1]);
                    let [a2, b2, c2] = self.value(&mut patches, base + 2, words[2], flags[2]);
                    let [a3, b3, c3] = self.value(&mut patches, base + 3, words[3], flags[3]);

                    let [p0, p1, p2, p3] = crate::simd::mul([a0, a1, a2, a3], [b0, b1, b2, b3]);
                    inner[0][0].fmadd(weight, p0 + c0);
                    inner[0][2].fmadd(weight, p1 + c1);

                    let da0 = a0 + a2;
                    let da1 = a1 + a3;
                    let db0 = b0 + b2;
                    let db1 = b1 + b3;
                    let [l, h, d0, d1] = crate::simd::mul(
                        [a0 + a1, a2 + a3, da0, da1],
                        [b0 + b1, b2 + b3, db0, db1],
                    );
                    inner[0][1].fmadd(weight, l);
                    inner[1][0].fmadd(weight, d0);
                    inner[1][1].fmadd(weight, (da0 + da1) * (db0 + db1));
                    inner[1][2].fmadd(weight, d1);

                    inner[2][0].fmadd(weight, p2 + c2);
                    inner[2][1].fmadd(weight, h);
                    inner[2][2].fmadd(weight, p3 + c3);
                }
                let mut total = [[F128Accumulator::default(); 3]; 3];
                for (dst, src) in total.iter_mut().zip(inner) {
                    for (t, v) in dst.iter_mut().zip(src) {
                        let reduced = v.reduce();
                        if reduced != ZERO {
                            t.fmadd(hi, reduced);
                        }
                    }
                }
                total
            })
            .reduce(
                || [[F128Accumulator::default(); 3]; 3],
                |mut l, r| {
                    for (lt, rt) in l.iter_mut().zip(r) {
                        for (a, b) in lt.iter_mut().zip(rt) {
                            a.merge(b);
                        }
                    }
                    l
                },
            );
        totals.map(|row| row.map(Accumulator::reduce))
    }

    /// The first cycle round under `eq`, which has bound nothing.
    fn first_round<const AT_ONE: bool>(&self, eq: &GruenSplitEqPolynomial<F128>) -> [F128; 3] {
        let lo = eq.e_in_current();
        let hi = eq.e_out_current();
        let block = 2 * lo.len();
        self.words
            .par_chunks(block)
            .zip(self.flags.par_chunks(block))
            .zip(hi.par_iter())
            .enumerate()
            .map(|(index, ((words, flags), &hi))| {
                let mut patches = PatchCursor::new(&self.patches, index * block);
                let mut inner = [F128Accumulator::default(); 3];
                for (pair, ((words, flags), &weight)) in words
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(flags.as_chunks::<2>().0)
                    .zip(lo)
                    .enumerate()
                {
                    let cycle = index * block + 2 * pair;
                    let pair = self.pair(&mut patches, cycle, words, flags);
                    residual_pair::<AT_ONE>(&mut inner, weight, pair);
                }
                let mut total = [F128Accumulator::default(); 3];
                for (total, value) in total.iter_mut().zip(inner) {
                    total.fmadd(hi, value.reduce());
                }
                total
            })
            .reduce(|| [F128Accumulator::default(); 3], merge)
            .map(Accumulator::reduce)
    }

    /// The pair `(cycle, cycle + 1)` bound at `r`: `v0 + r (v0 + v1)`. A
    /// regular pair reads `lift(w0) + lift_r(w0 ^ w1)`, `lift_r` being the
    /// lift scaled by `r`, and its flags' row-0 terms likewise.
    #[inline]
    fn bound(
        &self,
        patches: &mut PatchCursor<'_>,
        cycle: usize,
        words: &[[u64; 3]; 2],
        flags: &[u8; 2],
        lift_r: &FastLift,
        [r, row_zero_r]: [F128; 2],
    ) -> [F128; 3] {
        if (flags[0] | flags[1]) & IRREGULAR != 0 {
            return self
                .pair(patches, cycle, words, flags)
                .map(|[low, high]| low + r * (low + high));
        }
        let [low, high] = words;
        let mut bound: [F128; 3] = std::array::from_fn(|table| {
            self.lift.eval(low[table]) + lift_r.eval(low[table] ^ high[table])
        });
        let changed = flags[0] ^ flags[1];
        for (flag, table) in [(RIGHT_KEY_BIT, 1), (LESS_THAN, 2)] {
            if flags[0] & flag != 0 {
                bound[table] += self.row_zero;
            }
            if changed & flag != 0 {
                bound[table] += row_zero_r;
            }
        }
        bound
    }

    /// Binds the first cycle variable at the round's challenge into the
    /// `T / 2` tables of bank 0 and sums the round under its equality, as
    /// [`OuterDense::bind_reduce`] does; bank 1 becomes the next round's
    /// `T / 4` output.
    fn bind_reduce<const AT_ONE: bool>(
        self,
        banks: &mut Banks<CpuLane>,
        round: &DenseRound<'_>,
    ) -> [F128; 3] {
        let r = round.challenge;
        let lift_r = FastLift::new(&self.weights.map(|weight| r * weight));
        let scales = [r, r * self.row_zero];
        let remaining = self.flags.len() / 2;
        let out_chunk =
            round
                .chunks
                .output_chunk(round.round, remaining, 2 * round.eq.e_in_current().len());
        let mut bound: [Vec<F128>; 3] =
            std::array::from_fn(|_| unsafe_allocate_zero_vec(remaining));
        let words = self.words.as_chunks::<2>().0;
        let flags = self.flags.as_chunks::<2>().0;
        let (packed, lift_r) = (&self, &lift_r);
        let sums = bind_sum::<AT_ONE, _>(
            bound.each_mut().map(Vec::as_mut_slice),
            round.eq,
            out_chunk,
            |first| {
                let mut patches = PatchCursor::new(&packed.patches, 2 * first);
                move |entry| {
                    let (words, flags) = (&words[entry], &flags[entry]);
                    packed.bound(&mut patches, 2 * entry, words, flags, lift_r, scales)
                }
            },
        );
        *banks = [bound, std::array::from_fn(|_| Vec::new())];
        drop(self);
        sums
    }

    /// Evaluates one input quad `(4*entry..4*entry+4)` bound at `(r0, r1)` using
    /// the single L1D-resident 32 KiB `self.lift` table.
    #[inline]
    fn bound_quad(
        &self,
        patches: &mut PatchCursor<'_>,
        cycle: usize,
        words: &[[u64; 3]; 4],
        flags: &[u8; 4],
        [r0, r1, r01]: [F128; 3],
        row_zeros: [F128; 4],
    ) -> [F128; 3] {
        if (flags[0] | flags[1] | flags[2] | flags[3]) & IRREGULAR != 0 {
            let v0 = self.value(patches, cycle, words[0], flags[0]);
            let v1 = self.value(patches, cycle + 1, words[1], flags[1]);
            let v2 = self.value(patches, cycle + 2, words[2], flags[2]);
            let v3 = self.value(patches, cycle + 3, words[3], flags[3]);
            return std::array::from_fn(|t| {
                let lo = v0[t] + r0 * (v0[t] + v1[t]);
                let hi = v2[t] + r0 * (v2[t] + v3[t]);
                lo + r1 * (lo + hi)
            });
        }
        let mut bound: [F128; 3] = std::array::from_fn(|table| {
            let w0 = words[0][table];
            let w1 = words[1][table];
            let w2 = words[2][table];
            let w3 = words[3][table];
            let d1 = w0 ^ w1;
            let d2 = w0 ^ w2;
            let d3 = d1 ^ w2 ^ w3;
            if (d1 | d2 | d3) == 0 {
                return self.lift.eval(w0);
            }
            let mut acc = F128Accumulator::default();
            acc.add(self.lift.eval(w0));
            acc.fmadd(r0, self.lift.eval(d1));
            acc.fmadd(r1, self.lift.eval(d2));
            acc.fmadd(r01, self.lift.eval(d3));
            acc.reduce()
        });
        let f0 = flags[0];
        let f1 = f0 ^ flags[1];
        let f2 = f0 ^ flags[2];
        let f3 = f1 ^ flags[2] ^ flags[3];
        if (f0 | f1 | f2 | f3) != 0 {
            for (flag, table) in [(RIGHT_KEY_BIT, 1), (LESS_THAN, 2)] {
                if f0 & flag != 0 {
                    bound[table] += row_zeros[0];
                }
                if f1 & flag != 0 {
                    bound[table] += row_zeros[1];
                }
                if f2 & flag != 0 {
                    bound[table] += row_zeros[2];
                }
                if f3 & flag != 0 {
                    bound[table] += row_zeros[3];
                }
            }
        }
        bound
    }

    /// Binds the first two cycle variables `(r0, r1)` straight from the packed
    /// words into `T / 4` dense tables of bank 0, halving peak dense footprint.
    fn bind_reduce_two<const AT_ONE: bool>(
        self,
        banks: &mut Banks<CpuLane>,
        round: &DenseRound<'_>,
        r0: F128,
    ) -> [F128; 3] {
        let r1 = round.challenge;
        let r01 = r0 * r1;
        let row_zeros = [
            self.row_zero,
            r0 * self.row_zero,
            r1 * self.row_zero,
            r01 * self.row_zero,
        ];
        let remaining = self.flags.len() / 4;
        let out_chunk =
            round
                .chunks
                .output_chunk(round.round, remaining, 2 * round.eq.e_in_current().len());
        let mut bound: [Vec<F128>; 3] =
            std::array::from_fn(|_| unsafe_allocate_zero_vec(remaining));
        let words = self.words.as_chunks::<4>().0;
        let flags = self.flags.as_chunks::<4>().0;
        let packed = &self;
        let sums = bind_sum::<AT_ONE, _>(
            bound.each_mut().map(Vec::as_mut_slice),
            round.eq,
            out_chunk,
            |first| {
                let mut patches = PatchCursor::new(&packed.patches, 4 * first);
                move |entry| {
                    packed.bound_quad(
                        &mut patches,
                        4 * entry,
                        &words[entry],
                        &flags[entry],
                        [r0, r1, r01],
                        row_zeros,
                    )
                }
            },
        );
        *banks = [bound, std::array::from_fn(|_| Vec::new())];
        drop(self);
        sums
    }

    /// The final bind of a two-cycle trace at `challenge`.
    fn terminal(&self, challenge: F128) -> [F128; 3] {
        let words = [self.words[0], self.words[1]];
        let flags = [self.flags[0], self.flags[1]];
        self.pair(&mut PatchCursor::new(&self.patches, 0), 0, &words, &flags)
            .map(|[low, high]| low + challenge * (low + high))
    }
}

/// Host outer cycle state: packed bit words before the first cycle bind, then
/// in-place single-bank layout for `banks[0]`.
pub enum CpuCycleState {
    Packed(Box<PackedCycles>),
    Dense(DenseBankLayout),
}

/// Before the first cycle bind the banks are empty and the packed cycles
/// stand for them; after it bank 0 folds in place and bank 1 stays empty.
impl OuterDense for CpuLane {
    type CycleState = CpuCycleState;

    fn bind_reduce(
        _context: &(),
        state: &mut CpuCycleState,
        banks: &mut Banks<Self>,
        request: &OuterRequest<'_, DenseRound<'_>>,
    ) -> Result<[F128; 3], Infallible> {
        let round = request.operation();
        let next = std::mem::replace(state, CpuCycleState::Dense(DenseBankLayout::Dense));
        Ok(match next {
            CpuCycleState::Packed(mut packed) => match packed.second {
                SecondCycle::Ahead(ahead) => {
                    let r = round.challenge;
                    let r2 = r * r;
                    let sums = ahead.map(|[p0, p_inf, p1]| p0 + r * (p0 + p_inf + p1) + r2 * p_inf);
                    packed.second = SecondCycle::Deferred(r);
                    *state = CpuCycleState::Packed(packed);
                    sums
                }
                SecondCycle::Deferred(r0) if round.at_one() => {
                    packed.bind_reduce_two::<true>(banks, round, r0)
                }
                SecondCycle::Deferred(r0) => packed.bind_reduce_two::<false>(banks, round, r0),
                SecondCycle::Absent if round.at_one() => packed.bind_reduce::<true>(banks, round),
                SecondCycle::Absent => packed.bind_reduce::<false>(banks, round),
            },
            CpuCycleState::Dense(mut layout) => {
                let sums = bind_reduce(
                    banks,
                    &mut layout,
                    round.eq,
                    round.challenge,
                    round.round,
                    round.chunks,
                );
                *state = CpuCycleState::Dense(layout);
                sums
            }
        })
    }

    fn bind_terminal(
        _context: &(),
        state: CpuCycleState,
        banks: Banks<Self>,
        request: &OuterRequest<'_, TerminalBind>,
    ) -> Result<[F128; 3], Infallible> {
        let challenge = request.operation().challenge;
        Ok(match &state {
            CpuCycleState::Packed(packed) => packed.terminal(challenge),
            CpuCycleState::Dense(_) => terminal(&banks[0], challenge),
        })
    }
}

impl CpuLaneTables {
    /// The lanes over every cycle's `words` and `flags` in `geometry`, with
    /// the irregular cycles at `irregular` in increasing order. Refuses flags
    /// of another length and irregular cycles whose words or flags are not
    /// the irregular form.
    pub(super) fn new(
        words: Vec<[u64; 3]>,
        flags: Vec<u8>,
        irregular: &[usize],
        geometry: Geometry,
    ) -> Result<Self, OuterError> {
        let cycles = words.len();
        let consistent = flags.len() == cycles
            && irregular
                .par_iter()
                .all(|&cycle| words[cycle] == [0; 3] && flags[cycle] == IRREGULAR)
            && flags
                .par_iter()
                .filter(|&&flag| flag & IRREGULAR != 0)
                .count()
                == irregular.len();
        if !consistent {
            return Err(OuterError::LaneBlock(LaneBlockError {
                start: 0,
                len: flags.len(),
                cycles,
            }));
        }
        Ok(Self {
            lanes: CpuLanes::new(words, geometry),
            flags,
        })
    }

    /// The regular cycles' part of a row round: `q(0)`, the leading
    /// coefficient and, when the request says `at_one`, `q(1)` (zero
    /// otherwise).
    pub(super) fn position(
        &mut self,
        request: &OuterRequest<'_, PositionRecipe<'_>>,
    ) -> Result<[F128; 3], OuterError> {
        self.lanes.position_round(request.operation())
    }

    /// Sums the first cycle round under the handoff's equality as
    /// [`OuterDense::bind_reduce`] does, without a bind, from the packed words
    /// lifted at the handoff's row point with the patches at their cycles.
    /// The packed words stay as the cycle state; the banks stay empty until
    /// the first cycle bind.
    pub(super) fn cycle_first(
        self,
        request: OuterRequest<'_, LaneHandoff<'_>>,
    ) -> DenseReady<CpuLane> {
        let tau = request.point();
        let handoff = request.into_operation();
        let (row_zero, at_one) = (handoff.row_zero(), handoff.at_one());
        let LaneHandoff {
            weights,
            patches,
            eq,
        } = handoff;
        let lift = FastLift::new(weights);
        let Self { lanes, flags } = self;
        let mut packed = PackedCycles {
            words: lanes.source,
            flags,
            weights: *weights,
            lift,
            row_zero,
            patches,
            second: SecondCycle::Absent,
        };
        let sums = if packed.flags.len() >= 8 {
            if let (Some((low, high)), Some(&tau1)) = (
                eq.remaining_tables_after(1),
                tau.get(LANE_ROW_VARIABLES + 1),
            ) {
                let ahead = packed.first_round_ahead(low, high);
                packed.second = SecondCycle::Ahead(ahead);
                let [lo_p, _, hi_p] = ahead;
                let one_tau = ONE + tau1;
                std::array::from_fn(|k| one_tau * lo_p[k] + tau1 * hi_p[k])
            } else if at_one {
                packed.first_round::<true>(eq)
            } else {
                packed.first_round::<false>(eq)
            }
        } else if at_one {
            packed.first_round::<true>(eq)
        } else {
            packed.first_round::<false>(eq)
        };
        let empty = || std::array::from_fn(|_| Vec::new());
        (
            [empty(), empty()],
            CpuCycleState::Packed(Box::new(packed)),
            sums,
        )
    }
}

impl LaneTables for CpuLane {
    type Lanes = CpuLaneTables;

    fn position(
        _context: &(),
        lanes: &mut CpuLaneTables,
        request: &OuterRequest<'_, PositionRecipe<'_>>,
    ) -> Result<[F128; 3], OuterError> {
        lanes.position(request)
    }

    fn cycle_first(
        _context: &(),
        lanes: CpuLaneTables,
        request: OuterRequest<'_, LaneHandoff<'_>>,
    ) -> Result<DenseReady<Self>, OuterError> {
        Ok(lanes.cycle_first(request))
    }
}
