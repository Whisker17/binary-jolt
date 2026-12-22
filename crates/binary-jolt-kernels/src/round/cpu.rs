//! Host storage and traversal for the round engine.

use super::engine::RoundBackend;
use super::outer::{
    at_one, Banks, DenseChunks, DenseRound, OuterDense, OuterRequest, TerminalBind,
};
use super::pairs::bind_pair;
use super::scope::RoundScopeError;
use crate::fold::DenseFoldPlan;
use crate::residency::CpuResidency;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::GruenSplitEqPolynomial;
use rayon::prelude::*;
use std::convert::Infallible;

/// In-place single-bank layout for host outer dense tables (`banks[0]`; `banks[1]` stays empty).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseBankLayout {
    #[default]
    Dense,
    Strided {
        stride: usize,
        prefix: usize,
    },
}

impl RoundBackend for CpuResidency {
    type Field = Vec<F128>;

    #[inline]
    fn scope<T, H: RoundScopeError<Infallible>>(
        _context: &(),
        call: impl FnOnce() -> Result<T, H>,
    ) -> Result<T, H> {
        call()
    }
}

pub(crate) fn merge<const N: usize>(
    mut left: [F128Accumulator; N],
    right: [F128Accumulator; N],
) -> [F128Accumulator; N] {
    for (left, right) in left.iter_mut().zip(right) {
        left.merge(right);
    }
    left
}

/// Adds one pair of the residual `A B + C` at `weight`: `q(0)` from entry 0,
/// the leading coefficient `(A0 + A1)(B0 + B1)` and, when `AT_ONE`, `q(1)`
/// from entry 1.
#[inline]
pub(crate) fn residual_pair<const AT_ONE: bool>(
    sums: &mut [F128Accumulator; 3],
    weight: F128,
    [a, b, c]: [[F128; 2]; 3],
) {
    sums[0].fmadd(weight, a[0] * b[0] + c[0]);
    sums[1].fmadd(weight, (a[0] + a[1]) * (b[0] + b[1]));
    if AT_ONE {
        sums[2].fmadd(weight, a[1] * b[1] + c[1]);
    }
}

#[inline]
pub(crate) fn residual_block<const AT_ONE: bool>(
    a: &[[F128; 2]],
    b: &[[F128; 2]],
    c: &[[F128; 2]],
    weights: &[F128],
) -> [F128; 3] {
    #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
    if let Some(inner) = crate::simd::residuals::<AT_ONE>(a, b, c, weights) {
        return inner;
    }
    let mut inner = [F128Accumulator::default(); 3];
    for (row, &weight) in weights.iter().enumerate() {
        residual_pair::<AT_ONE>(&mut inner, weight, [a[row], b[row], c[row]]);
    }
    inner.map(Accumulator::reduce)
}

/// Dense cycle round `round` over host bank 0 in place after `eq` bound
/// `challenge`, summing `q(1)` exactly when `eq` vanishes at one. Bank 1 is
/// unused and left empty.
pub(crate) fn bind_reduce(
    banks: &mut Banks<CpuResidency>,
    layout: &mut DenseBankLayout,
    eq: &GruenSplitEqPolynomial<F128>,
    challenge: F128,
    round: usize,
    chunks: &DenseChunks,
) -> [F128; 3] {
    if at_one(eq) {
        bind_reduce_at::<true>(&mut banks[0], layout, eq, challenge, round, chunks)
    } else {
        bind_reduce_at::<false>(&mut banks[0], layout, eq, challenge, round, chunks)
    }
}

fn bind_reduce_at<const AT_ONE: bool>(
    bank: &mut [Vec<F128>; 3],
    layout: &mut DenseBankLayout,
    eq: &GruenSplitEqPolynomial<F128>,
    challenge: F128,
    round: usize,
    chunks: &DenseChunks,
) -> [F128; 3] {
    let lo = eq.e_in_current();
    let hi = eq.e_out_current();
    let out_block = 2 * lo.len();
    let storage = bank[0].len();
    let (in_stride, in_prefix, out_chunk, chunks_count, remaining) = match *layout {
        DenseBankLayout::Dense => {
            let remaining = storage / 2;
            let out_chunk = chunks.output_chunk(round, remaining, out_block);
            let in_stride = 2 * out_chunk;
            (
                in_stride,
                in_stride,
                out_chunk,
                storage / in_stride,
                remaining,
            )
        }
        DenseBankLayout::Strided { stride, prefix } => {
            let chunks_count = storage / stride;
            let out_chunk = prefix / 2;
            (
                stride,
                prefix,
                out_chunk,
                chunks_count,
                chunks_count * out_chunk,
            )
        }
    };
    let [ba, bb, bc] = bank;
    let sums = ba
        .par_chunks_mut(in_stride)
        .zip(bb.par_chunks_mut(in_stride))
        .zip(bc.par_chunks_mut(in_stride))
        .enumerate()
        .map(|(chunk, ((ca, cb), cc))| {
            let ca = &mut ca[..in_prefix];
            let cb = &mut cb[..in_prefix];
            let cc = &mut cc[..in_prefix];
            let mut total = [F128Accumulator::default(); 3];
            let first = chunk * out_chunk / out_block;
            let num_blocks = out_chunk / out_block;
            for lane in [&mut *ca, &mut *cb, &mut *cc] {
                crate::simd::fold(lane, challenge);
            }
            let [a, b, c] = [ca, cb, cc].map(|lane| lane[..out_chunk].as_chunks::<2>().0);
            for block in 0..num_blocks {
                let start = block * lo.len();
                let inner = residual_block::<AT_ONE>(&a[start..], &b[start..], &c[start..], lo);
                for (total, value) in total.iter_mut().zip(inner) {
                    total.fmadd(hi[first + block], value);
                }
            }
            total
        })
        .reduce(|| [F128Accumulator::default(); 3], merge)
        .map(Accumulator::reduce);

    if chunks_count == 1 {
        for lane in bank.iter_mut() {
            lane.truncate(out_chunk);
        }
        *layout = DenseBankLayout::Dense;
    } else if remaining > 1 << 17 && out_chunk >= 4 * lo.len() && out_chunk >= 4 {
        *layout = DenseBankLayout::Strided {
            stride: in_stride,
            prefix: out_chunk,
        };
    } else {
        if let Ok(plan) = DenseFoldPlan::new(storage, in_stride, in_prefix, 1) {
            bank.par_iter_mut().for_each(|lane| {
                let _ = plan.compact(lane);
            });
        }
        *layout = DenseBankLayout::Dense;
    }
    sums
}

/// Writes the bound tables `output` of one cycle round and sums the next
/// round's residual under `eq`. The output splits into parallel chunks of
/// `out_chunk` entries; `reader(s)` serves the chunk that starts at entry `s`,
/// and calling it on `o` gives entry `o` of the three bound tables, for every
/// entry of the chunk in increasing order. Entries `2q` and `2q + 1` form
/// residual pair `q`.
pub(crate) fn bind_sum<const AT_ONE: bool, R: FnMut(usize) -> [F128; 3]>(
    output: [&mut [F128]; 3],
    eq: &GruenSplitEqPolynomial<F128>,
    out_chunk: usize,
    reader: impl Fn(usize) -> R + Sync,
) -> [F128; 3] {
    let lo = eq.e_in_current();
    let hi = eq.e_out_current();
    let out_block = 2 * lo.len();
    let [oa, ob, oc] = output;
    oa.par_chunks_mut(out_chunk)
        .zip(ob.par_chunks_mut(out_chunk))
        .zip(oc.par_chunks_mut(out_chunk))
        .enumerate()
        .map(|(chunk, ((oa, ob), oc))| {
            let mut total = [F128Accumulator::default(); 3];
            let mut bound = reader(chunk * out_chunk);
            let first = chunk * out_chunk / out_block;
            let pairs = lo.len();
            for (block, ((oa, ob), oc)) in oa
                .chunks_exact_mut(out_block)
                .zip(ob.chunks_exact_mut(out_block))
                .zip(oc.chunks_exact_mut(out_block))
                .enumerate()
            {
                let start = chunk * out_chunk + block * out_block;
                let mut inner0 = [F128Accumulator::default(); 3];
                let mut inner1 = [F128Accumulator::default(); 3];
                let mut pair = 0;
                while pair + 1 < pairs {
                    let o0 = 2 * pair;
                    let [a0, b0, c0] = bound(start + o0);
                    let [a1, b1, c1] = bound(start + o0 + 1);
                    let [a2, b2, c2] = bound(start + o0 + 2);
                    let [a3, b3, c3] = bound(start + o0 + 3);
                    oa[o0] = a0;
                    oa[o0 + 1] = a1;
                    oa[o0 + 2] = a2;
                    oa[o0 + 3] = a3;
                    ob[o0] = b0;
                    ob[o0 + 1] = b1;
                    ob[o0 + 2] = b2;
                    ob[o0 + 3] = b3;
                    oc[o0] = c0;
                    oc[o0 + 1] = c1;
                    oc[o0 + 2] = c2;
                    oc[o0 + 3] = c3;
                    residual_pair::<AT_ONE>(&mut inner0, lo[pair], [[a0, a1], [b0, b1], [c0, c1]]);
                    residual_pair::<AT_ONE>(
                        &mut inner1,
                        lo[pair + 1],
                        [[a2, a3], [b2, b3], [c2, c3]],
                    );
                    pair += 2;
                }
                if pair < pairs {
                    let o0 = 2 * pair;
                    let [a0, b0, c0] = bound(start + o0);
                    let [a1, b1, c1] = bound(start + o0 + 1);
                    oa[o0] = a0;
                    oa[o0 + 1] = a1;
                    ob[o0] = b0;
                    ob[o0 + 1] = b1;
                    oc[o0] = c0;
                    oc[o0 + 1] = c1;
                    residual_pair::<AT_ONE>(&mut inner0, lo[pair], [[a0, a1], [b0, b1], [c0, c1]]);
                }
                let inner = merge(inner0, inner1);
                for (total, value) in total.iter_mut().zip(inner) {
                    total.fmadd(hi[first + block], value.reduce());
                }
            }
            total
        })
        .reduce(|| [F128Accumulator::default(); 3], merge)
        .map(Accumulator::reduce)
}

/// The final bind of host tables at `challenge`.
pub(crate) fn terminal(bank: &[Vec<F128>; 3], challenge: F128) -> [F128; 3] {
    std::array::from_fn(|lane| bind_pair(bank[lane][0], bank[lane][1], challenge))
}

impl OuterDense for CpuResidency {
    type CycleState = DenseBankLayout;
    fn bind_reduce(
        _context: &(),
        state: &mut DenseBankLayout,
        banks: &mut Banks<Self>,
        request: &OuterRequest<'_, DenseRound<'_>>,
    ) -> Result<[F128; 3], Infallible> {
        let round = request.operation();
        Ok(bind_reduce(
            banks,
            state,
            round.eq,
            round.challenge,
            round.round,
            round.chunks,
        ))
    }

    fn bind_terminal(
        _context: &(),
        _state: DenseBankLayout,
        banks: Banks<Self>,
        request: &OuterRequest<'_, TerminalBind>,
    ) -> Result<[F128; 3], Infallible> {
        Ok(terminal(&banks[0], request.operation().challenge))
    }
}
