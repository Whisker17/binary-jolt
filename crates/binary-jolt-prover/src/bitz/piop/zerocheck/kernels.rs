//! Lazy-reduction zerocheck kernels: round sums, materialization, and fused
//! bind-and-sum passes over [`SplitEq`].

use binary_jolt_integer::{
    LazyKernel, LazyOps, LazyResidue, ProductSum, ProofPrime, Reduction, Residue, ResidueSum,
};
use binary_jolt_kernels::round::recipe;
use rayon::prelude::*;

use super::{
    witness_tails, BlockWitness, LazyRecipe, OutputForms, ProverError, SplitEq, Tables, Terms,
};
use crate::bitz::piop::ops::merge_product_sums;

/// `sum_p w(p) term(p)` per equation over one block's tables using [`SplitEq`].
pub(in crate::bitz::piop) struct RoundSums<'a, 'q> {
    pub fq: ProofPrime<'q>,
    pub weights: &'a SplitEq<'q>,
    pub tables: &'a Tables<'q>,
    pub terms: Terms,
}

#[inline(always)]
fn add_lazy_pair<'q, K: Reduction>(
    ops: LazyOps<'q, K>,
    sums: &mut [ProductSum<'q>; 2],
    weight: Residue<'q>,
    a: [LazyResidue<'q>; 2],
    b: [LazyResidue<'q>; 2],
    c: [LazyResidue<'q>; 2],
    terms: Terms,
) {
    let recipe_ops = LazyRecipe(ops);
    let endpoint = recipe::rank_one_endpoint(&recipe_ops, a, b, c, terms.endpoint());
    let leading = recipe::rank_one_leading(&recipe_ops, a, b).evaluate(&recipe_ops);
    sums[0].add(weight, endpoint);
    sums[1].add(weight, leading);
}

impl<'q> LazyKernel<'q> for RoundSums<'_, 'q> {
    type Output = Vec<[ProductSum<'q>; 2]>;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let fq = &self.fq;
        let e_in = self.weights.e_in();
        let e_out = self.weights.e_out();
        let in_len = e_in.len();
        let empty = || [ProductSum::default(); 2];
        // Tables::new fixes the catalog dummy. Binding preserves its zero
        // residual; only a mixed boundary pair can contribute beyond full pairs.
        self.tables
            .0
            .iter()
            .map(|[a, b, c]| {
                if a.prefix().is_empty() {
                    return empty();
                }
                if e_out.len() == 1 {
                    let (a_pairs, a_boundary) = a.prefix().as_chunks::<2>();
                    let (b_pairs, b_boundary) = b.prefix().as_chunks::<2>();
                    let (c_pairs, c_boundary) = c.prefix().as_chunks::<2>();
                    type RoundPair<'b, 'q> = (
                        (
                            (&'b Residue<'q>, &'b [Residue<'q>; 2]),
                            &'b [Residue<'q>; 2],
                        ),
                        &'b [Residue<'q>; 2],
                    );
                    let step =
                        |mut sums: [ProductSum<'q>; 2],
                         (((&weight, a), b), c): RoundPair<'_, 'q>| {
                            add_lazy_pair(
                                ops,
                                &mut sums,
                                weight,
                                a.map(LazyResidue::from),
                                b.map(LazyResidue::from),
                                c.map(LazyResidue::from),
                                self.terms,
                            );
                            sums
                        };
                    let mut sums = if a_pairs.len() < 512 {
                        e_in.iter()
                            .zip(a_pairs)
                            .zip(b_pairs)
                            .zip(c_pairs)
                            .fold(empty(), step)
                    } else {
                        e_in.par_iter()
                            .zip(a_pairs)
                            .zip(b_pairs)
                            .zip(c_pairs)
                            .fold(empty, step)
                            .reduce(empty, merge_product_sums)
                    };
                    if let Some((&even, &weight)) = a_boundary.first().zip(e_in.get(a_pairs.len()))
                    {
                        add_lazy_pair(
                            ops,
                            &mut sums,
                            weight,
                            [even.into(), a.tail().into()],
                            [b_boundary[0].into(), b.tail().into()],
                            [c_boundary[0].into(), c.tail().into()],
                            self.terms,
                        );
                    }
                    if e_out[0] == fq.one() {
                        sums
                    } else {
                        let mut scaled = empty();
                        for (dst, src) in scaled.iter_mut().zip(sums) {
                            dst.add(e_out[0], src.reduce(fq));
                        }
                        scaled
                    }
                } else {
                    let live_slots = a.prefix().len();
                    let live_pairs = live_slots.div_ceil(2);
                    let live_outer = live_pairs.div_ceil(in_len);
                    let a_pre = a.prefix();
                    let b_pre = b.prefix();
                    let c_pre = c.prefix();
                    let (ta, tb, tc) = (a.tail(), b.tail(), c.tail());
                    let run_outer = |mut outer: [ProductSum<'q>; 2], o: usize| {
                        let mut inner = empty();
                        let base = o * in_len;
                        let count = (live_pairs - base).min(in_len);
                        let full = (live_slots - 2 * base) / 2;
                        let full = full.min(count);
                        for (i, &w_in) in e_in.iter().enumerate().take(full) {
                            let p = 2 * (base + i);
                            add_lazy_pair(
                                ops,
                                &mut inner,
                                w_in,
                                [a_pre[p].into(), a_pre[p + 1].into()],
                                [b_pre[p].into(), b_pre[p + 1].into()],
                                [c_pre[p].into(), c_pre[p + 1].into()],
                                self.terms,
                            );
                        }
                        if full < count {
                            let p = 2 * (base + full);
                            add_lazy_pair(
                                ops,
                                &mut inner,
                                e_in[full],
                                [a_pre[p].into(), ta.into()],
                                [b_pre[p].into(), tb.into()],
                                [c_pre[p].into(), tc.into()],
                                self.terms,
                            );
                        }
                        let w_out = e_out[o];
                        outer[0].add(w_out, inner[0].reduce(fq));
                        outer[1].add(w_out, inner[1].reduce(fq));
                        outer
                    };
                    if live_pairs < 512 {
                        (0..live_outer).fold(empty(), run_outer)
                    } else {
                        (0..live_outer)
                            .into_par_iter()
                            .fold(empty, run_outer)
                            .reduce(empty, merge_product_sums)
                    }
                }
            })
            .collect()
    }
}

/// Fuses round 0 materialization with round 1 zerocheck sum accumulation over
/// [`SplitEq`], avoiding a full round-trip of `[A, B, C]` through memory.
pub(super) struct MaterializeAndSum<'a, 'q> {
    fq: ProofPrime<'q>,
    witness: &'a BlockWitness<'q, 'a>,
    pairs: usize,
    radix: Residue<'q>,
    scaled_r: Residue<'q>,
    outputs: [OutputForms<'q>; 2],
    weights: &'a SplitEq<'q>,
    terms: Terms,
}

impl<'a, 'q> MaterializeAndSum<'a, 'q> {
    pub(super) fn new(
        fq: &ProofPrime<'q>,
        witness: &'a BlockWitness<'q, 'a>,
        pairs: usize,
        r: Residue<'q>,
        weights: &'a SplitEq<'q>,
        terms: Terms,
    ) -> Self {
        let radix = fq.radix();
        Self {
            fq: *fq,
            witness,
            pairs,
            radix,
            scaled_r: fq.mul(r, radix),
            outputs: [fq.sub(fq.one(), r), r].map(|weight| witness.outputs_times(fq, weight)),
            weights,
            terms,
        }
    }
}

impl<'q> LazyKernel<'q> for MaterializeAndSum<'_, 'q> {
    type Output = Result<(Tables<'q>, Vec<[ProductSum<'q>; 2]>), ProverError>;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let fq = &self.fq;
        let witness = self.witness;
        let equations = witness.equations();
        let computed = witness.computed_slots();
        let live_slots = computed.div_ceil(2);
        let tails = witness_tails(fq, witness);
        let mut prefix: Vec<[Vec<Residue<'q>>; 3]> = (0..equations)
            .map(|_| [(); 3].map(|()| vec![fq.zero(); live_slots]))
            .collect();
        if live_slots == 0 {
            let tables = Tables::new(fq, witness, prefix, self.pairs)?;
            return Ok((tables, vec![[ProductSum::default(); 2]; equations]));
        }
        let (radix, scaled_r) = (self.radix.into(), self.scaled_r.into());
        let times = |scale: LazyResidue<'q>, value: i128| {
            ops.neg_if(ops.mul_unscaled(scale, value.unsigned_abs()), value < 0)
        };
        let bound_lazy =
            |even: i128, odd: i128| ops.add(times(radix, even), times(scaled_r, odd - even));
        let e_in = self.weights.e_in();
        let e_out = self.weights.e_out();
        let in_len = e_in.len();
        let single_outer = e_out.len() == 1;
        let chunk_slots = if single_outer { 512 } else { 2 * in_len };
        let mut output_tiles: Vec<Vec<_>> = prefix
            .iter_mut()
            .map(|[a, b, c]| {
                a.chunks_mut(chunk_slots)
                    .zip(b.chunks_mut(chunk_slots))
                    .zip(c.chunks_mut(chunk_slots))
                    .collect()
            })
            .collect();
        let num_jobs = live_slots.div_ceil(chunk_slots);
        let mut jobs: Vec<Vec<_>> = (0..num_jobs)
            .map(|_| Vec::with_capacity(equations))
            .collect();
        for eq_tiles in &mut output_tiles {
            for (job, tile) in jobs.iter_mut().zip(eq_tiles.drain(..)) {
                job.push(tile);
            }
        }
        let dummy = witness.dummy_array();
        let [out_low, out_high] = &self.outputs;
        let empty_state = || {
            (
                vec![[ProductSum::default(); 2]; equations],
                if single_outer {
                    Vec::new()
                } else {
                    vec![[ProductSum::default(); 2]; equations]
                },
            )
        };
        type MatJob<'b, 'q> = (
            usize,
            Vec<(
                (&'b mut [Residue<'q>], &'b mut [Residue<'q>]),
                &'b mut [Residue<'q>],
            )>,
        );
        let run_job = |mut state: (Vec<[ProductSum<'q>; 2]>, Vec<[ProductSum<'q>; 2]>),
                       (job_idx, mut eq_slices): MatJob<'_, 'q>| {
            let (acc, inner) = &mut state;
            let slot_start = job_idx * chunk_slots;
            let pair_start = slot_start / 2;
            let job_slots = (live_slots - slot_start).min(chunk_slots);
            let job_pairs = job_slots.div_ceil(2);
            if !single_outer {
                inner.fill([ProductSum::default(); 2]);
            }
            for i in 0..job_pairs {
                let local = 2 * i;
                let q = pair_start + i;
                let s0 = 4 * q;
                let v0 = witness.views(s0);
                let v1 = if s0 + 1 < computed {
                    witness.views(s0 + 1)
                } else {
                    dummy
                };
                let has_odd = local + 1 < job_slots;
                let odd_views = if has_odd {
                    let v2 = witness.views(s0 + 2);
                    let v3 = if s0 + 3 < computed {
                        witness.views(s0 + 3)
                    } else {
                        dummy
                    };
                    Some((v2, v3))
                } else {
                    None
                };
                let w = if single_outer { e_in[q] } else { e_in[i] };
                for (e, ((a_out, b_out), c_out)) in eq_slices.iter_mut().enumerate() {
                    let (a0_i, b0_i) = witness.left_right(&v0, e);
                    let (a1_i, b1_i) = witness.left_right(&v1, e);
                    let a0_lazy = bound_lazy(a0_i, a1_i);
                    let b0_lazy = bound_lazy(b0_i, b1_i);
                    let mut c0_sum = ResidueSum::default();
                    out_low.add_output(&mut c0_sum, &v0, e);
                    out_high.add_output(&mut c0_sum, &v1, e);
                    let c0 = c0_sum.reduce(fq);
                    a_out[local] = ops.canonical(a0_lazy);
                    b_out[local] = ops.canonical(b0_lazy);
                    c_out[local] = c0;

                    let (a1_lazy, b1_lazy, c1) = if let Some((v2, v3)) = &odd_views {
                        let (a2_i, b2_i) = witness.left_right(v2, e);
                        let (a3_i, b3_i) = witness.left_right(v3, e);
                        let a1_lazy = bound_lazy(a2_i, a3_i);
                        let b1_lazy = bound_lazy(b2_i, b3_i);
                        let mut c1_sum = ResidueSum::default();
                        out_low.add_output(&mut c1_sum, v2, e);
                        out_high.add_output(&mut c1_sum, v3, e);
                        let c1 = c1_sum.reduce(fq);
                        a_out[local + 1] = ops.canonical(a1_lazy);
                        b_out[local + 1] = ops.canonical(b1_lazy);
                        c_out[local + 1] = c1;
                        (a1_lazy, b1_lazy, c1)
                    } else {
                        let [ta, tb, tc] = tails[e];
                        (ta.into(), tb.into(), tc)
                    };
                    let target = if single_outer {
                        &mut acc[e]
                    } else {
                        &mut inner[e]
                    };
                    add_lazy_pair(
                        ops,
                        target,
                        w,
                        [a0_lazy, a1_lazy],
                        [b0_lazy, b1_lazy],
                        [c0.into(), c1.into()],
                        self.terms,
                    );
                }
            }
            if !single_outer {
                let w_out = e_out[job_idx];
                for (dst, src) in acc.iter_mut().zip(inner.iter().copied()) {
                    dst[0].add(w_out, src[0].reduce(fq));
                    dst[1].add(w_out, src[1].reduce(fq));
                }
            }
            state
        };
        let (mut outer_sums, _) = if live_slots < 1024 {
            jobs.into_iter().enumerate().fold(empty_state(), run_job)
        } else {
            jobs.into_par_iter()
                .enumerate()
                .fold(empty_state, run_job)
                .reduce(empty_state, |mut left, right| {
                    for (left, right) in left.0.iter_mut().zip(right.0) {
                        *left = merge_product_sums(*left, right);
                    }
                    left
                })
        };
        if single_outer && e_out[0] != fq.one() {
            let w_out = e_out[0];
            for eq in &mut outer_sums {
                let [v0, v1] = eq.map(|s| s.reduce(fq));
                *eq = [ProductSum::default(); 2];
                eq[0].add(w_out, v0);
                eq[1].add(w_out, v1);
            }
        }
        let tables = Tables::new(fq, witness, prefix, self.pairs)?;
        Ok((tables, outer_sums))
    }
}

/// Fuses folding `[A, B, C]` at `r` with accumulating the next round's
/// zerocheck sums directly from registers using [`SplitEq`].
pub(super) struct FoldAndSum<'a, 'q> {
    pub(super) fq: ProofPrime<'q>,
    pub(super) tables: &'a mut Tables<'q>,
    pub(super) scratch: &'a mut [Vec<Residue<'q>>; 3],
    pub(super) weights: &'a SplitEq<'q>,
    pub(super) r: Residue<'q>,
    pub(super) terms: Terms,
}

impl<'q> LazyKernel<'q> for FoldAndSum<'_, 'q> {
    type Output = Result<Vec<[ProductSum<'q>; 2]>, ProverError>;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let fq = &self.fq;
        let r = LazyResidue::from(self.r);
        let e_in = self.weights.e_in();
        let e_out = self.weights.e_out();
        let in_len = e_in.len();
        let single_outer = e_out.len() == 1;
        let chunk_slots = if single_outer { 512 } else { 2 * in_len };
        let empty = || [ProductSum::default(); 2];
        let mut results = Vec::with_capacity(self.tables.0.len());
        for [a, b, c] in &mut self.tables.0 {
            if a.len < 2 {
                return Err(ProverError::Shape);
            }
            let new_len = a.len / 2;
            let new_live = a.prefix.len().div_ceil(2);
            let [sa, sb, sc] = self.scratch;
            sa.resize(new_live, fq.zero());
            sb.resize(new_live, fq.zero());
            sc.resize(new_live, fq.zero());
            let mut sums = if new_live == 0 {
                empty()
            } else {
                let a_pre = a.prefix.as_slice();
                let b_pre = b.prefix.as_slice();
                let c_pre = c.prefix.as_slice();
                let (ta, tb, tc) = (a.tail, b.tail, c.tail);
                let at = |slice: &[Residue<'q>], tail: Residue<'q>, idx: usize| {
                    slice.get(idx).copied().unwrap_or(tail).into()
                };
                type FoldTile<'b, 'q> = (
                    usize,
                    (
                        (&'b mut [Residue<'q>], &'b mut [Residue<'q>]),
                        &'b mut [Residue<'q>],
                    ),
                );
                let fold_tile =
                    |mut acc: [ProductSum<'q>; 2],
                     (job_idx, ((a_out, b_out), c_out)): FoldTile<'_, 'q>| {
                        let slot_start = job_idx * chunk_slots;
                        let pair_start = slot_start / 2;
                        let job_slots = a_out.len();
                        let job_pairs = job_slots.div_ceil(2);
                        let mut inner = empty();
                        let target = if single_outer { &mut acc } else { &mut inner };
                        let full_quads =
                            (a_pre.len().saturating_sub(4 * pair_start) / 4).min(job_slots / 2);
                        let w_slice = if single_outer {
                            &e_in[pair_start..pair_start + job_pairs]
                        } else {
                            &e_in[..job_pairs]
                        };
                        if full_quads > 0 {
                            let src = 4 * pair_start;
                            let a_quads = a_pre[src..src + 4 * full_quads].as_chunks::<4>().0;
                            let b_quads = b_pre[src..src + 4 * full_quads].as_chunks::<4>().0;
                            let c_quads = c_pre[src..src + 4 * full_quads].as_chunks::<4>().0;
                            let a_dst = a_out[..2 * full_quads].as_chunks_mut::<2>().0;
                            let b_dst = b_out[..2 * full_quads].as_chunks_mut::<2>().0;
                            let c_dst = c_out[..2 * full_quads].as_chunks_mut::<2>().0;
                            for (i, ((aq, bq), cq)) in
                                a_quads.iter().zip(b_quads).zip(c_quads).enumerate()
                            {
                                let a0 = ops.fold(r, aq[0].into(), aq[1].into());
                                let a1 = ops.fold(r, aq[2].into(), aq[3].into());
                                let b0 = ops.fold(r, bq[0].into(), bq[1].into());
                                let b1 = ops.fold(r, bq[2].into(), bq[3].into());
                                let c0 = ops.fold(r, cq[0].into(), cq[1].into());
                                let c1 = ops.fold(r, cq[2].into(), cq[3].into());
                                a_dst[i] = [ops.canonical(a0), ops.canonical(a1)];
                                b_dst[i] = [ops.canonical(b0), ops.canonical(b1)];
                                c_dst[i] = [ops.canonical(c0), ops.canonical(c1)];
                                add_lazy_pair(
                                    ops,
                                    target,
                                    w_slice[i],
                                    [a0, a1],
                                    [b0, b1],
                                    [c0, c1],
                                    self.terms,
                                );
                            }
                        }
                        for (i, &w) in w_slice.iter().enumerate().skip(full_quads) {
                            let local = 2 * i;
                            let s = 4 * (pair_start + i);
                            let a0_lazy = ops.fold(r, at(a_pre, ta, s), at(a_pre, ta, s + 1));
                            let b0_lazy = ops.fold(r, at(b_pre, tb, s), at(b_pre, tb, s + 1));
                            let c0_lazy = ops.fold(r, at(c_pre, tc, s), at(c_pre, tc, s + 1));
                            a_out[local] = ops.canonical(a0_lazy);
                            b_out[local] = ops.canonical(b0_lazy);
                            c_out[local] = ops.canonical(c0_lazy);
                            let (a1_lazy, b1_lazy, c1_lazy) = if local + 1 < job_slots {
                                let a1 = ops.fold(r, at(a_pre, ta, s + 2), at(a_pre, ta, s + 3));
                                let b1 = ops.fold(r, at(b_pre, tb, s + 2), at(b_pre, tb, s + 3));
                                let c1 = ops.fold(r, at(c_pre, tc, s + 2), at(c_pre, tc, s + 3));
                                a_out[local + 1] = ops.canonical(a1);
                                b_out[local + 1] = ops.canonical(b1);
                                c_out[local + 1] = ops.canonical(c1);
                                (a1, b1, c1)
                            } else {
                                (ta.into(), tb.into(), tc.into())
                            };
                            add_lazy_pair(
                                ops,
                                target,
                                w,
                                [a0_lazy, a1_lazy],
                                [b0_lazy, b1_lazy],
                                [c0_lazy, c1_lazy],
                                self.terms,
                            );
                        }
                        if !single_outer {
                            let w_out = e_out[job_idx];
                            acc[0].add(w_out, inner[0].reduce(fq));
                            acc[1].add(w_out, inner[1].reduce(fq));
                        }
                        acc
                    };
                if new_live < 1024 {
                    sa.chunks_mut(chunk_slots)
                        .zip(sb.chunks_mut(chunk_slots))
                        .zip(sc.chunks_mut(chunk_slots))
                        .enumerate()
                        .fold(empty(), fold_tile)
                } else {
                    sa.par_chunks_mut(chunk_slots)
                        .zip(sb.par_chunks_mut(chunk_slots))
                        .zip(sc.par_chunks_mut(chunk_slots))
                        .enumerate()
                        .fold(empty, fold_tile)
                        .reduce(empty, merge_product_sums)
                }
            };
            if single_outer && new_live > 0 && e_out[0] != fq.one() {
                let [v0, v1] = sums.map(|s| s.reduce(fq));
                sums = empty();
                sums[0].add(e_out[0], v0);
                sums[1].add(e_out[0], v1);
            }
            std::mem::swap(&mut a.prefix, sa);
            std::mem::swap(&mut b.prefix, sb);
            std::mem::swap(&mut c.prefix, sc);
            a.len = new_len;
            b.len = new_len;
            c.len = new_len;
            results.push(sums);
        }
        Ok(results)
    }
}

/// A block's tables after round 0's challenge `r`, from its integer slots.
/// Per pair, `A(r) = A(2p) + r dA` takes two unscaled products of residues
/// pre-scaled by the radix, and `C(r)` is one sum over both slots' output
/// terms, pre-scaled by `1 - r` and `r`.
pub(in crate::bitz::piop) struct Materialize<'a, 'q> {
    fq: ProofPrime<'q>,
    witness: &'a BlockWitness<'q, 'a>,
    pairs: usize,
    /// `2^128` and `r 2^128`.
    radix: Residue<'q>,
    scaled_r: Residue<'q>,
    /// The output forms times `1 - r` and `r`.
    outputs: [OutputForms<'q>; 2],
}

impl<'a, 'q> Materialize<'a, 'q> {
    pub fn new(
        fq: &ProofPrime<'q>,
        witness: &'a BlockWitness<'q, 'a>,
        pairs: usize,
        r: Residue<'q>,
    ) -> Self {
        let radix = fq.radix();
        Self {
            fq: *fq,
            witness,
            pairs,
            radix,
            scaled_r: fq.mul(r, radix),
            outputs: [fq.sub(fq.one(), r), r].map(|weight| witness.outputs_times(fq, weight)),
        }
    }
}

impl<'q> LazyKernel<'q> for Materialize<'_, 'q> {
    type Output = Result<Tables<'q>, ProverError>;

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let fq = &self.fq;
        let witness = self.witness;
        let (radix, scaled_r) = (self.radix.into(), self.scaled_r.into());
        // `scale * value` for a residue `scale` pre-multiplied by the radix.
        let times = |scale: LazyResidue<'q>, value: i128| {
            ops.neg_if(ops.mul_unscaled(scale, value.unsigned_abs()), value < 0)
        };
        let bound = |even: i128, odd: i128| {
            ops.canonical(ops.add(times(radix, even), times(scaled_r, odd - even)))
        };
        let live_pairs = witness.computed_slots().div_ceil(2);
        let mut prefix: Vec<[Vec<Residue<'q>>; 3]> = (0..witness.equations())
            .map(|_| [(); 3].map(|()| vec![fq.zero(); live_pairs]))
            .collect();
        let tiles: Vec<_> = prefix
            .iter_mut()
            .map(|columns| {
                let [a, b, c] = columns;
                a.par_chunks_mut(256)
                    .zip(b.par_chunks_mut(256))
                    .zip(c.par_chunks_mut(256))
            })
            .collect();
        // Decode each bounded tile once for all class equations.
        let mut output_tiles: Vec<Vec<_>> = tiles.into_iter().map(|tile| tile.collect()).collect();
        let mut jobs: Vec<Vec<_>> = (0..live_pairs.div_ceil(256)).map(|_| Vec::new()).collect();
        for equation in &mut output_tiles {
            for (job, output) in jobs.iter_mut().zip(equation.drain(..)) {
                job.push(output);
            }
        }
        jobs.into_par_iter()
            .enumerate()
            .for_each(|(tile, mut equations)| {
                let start = tile * 256;
                let count = (live_pairs - start).min(256);
                for (offset, pair) in (start..start + count).enumerate() {
                    let even = witness.views(2 * pair);
                    let odd = if 2 * pair + 1 < witness.computed_slots() {
                        witness.views(2 * pair + 1)
                    } else {
                        witness.dummy_array()
                    };
                    for (e, ((a, b), c)) in equations.iter_mut().enumerate() {
                        let (a0, b0) = witness.left_right(&even, e);
                        let (a1, b1) = witness.left_right(&odd, e);
                        let mut output = ResidueSum::default();
                        let [low, high] = &self.outputs;
                        low.add_output(&mut output, &even, e);
                        high.add_output(&mut output, &odd, e);
                        [a[offset], b[offset], c[offset]] =
                            [bound(a0, a1), bound(b0, b1), output.reduce(fq)];
                    }
                }
            });
        Tables::new(fq, witness, prefix, self.pairs)
    }
}
