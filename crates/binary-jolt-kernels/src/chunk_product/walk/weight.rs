//! Split-equality bytecode cycle weights without materializing a cycle-length table.

use super::walk;
use crate::chunk_product::{BytecodeWeightPlan, ChunkProductError, ZERO};
use crate::round::eq::{bind_eq, split_eq};
use crate::round::RoundError;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::GruenSplitEqPolynomial;

const ONE: F128 = F128::from_raw(1);
/// Checked bytecode weight recipes contain at most three distinct non-Boolean
/// points; storing them inline avoids per-block heap allocations on the hot path.
const INLINE_BLOCK_TERMS: usize = 3;

/// One distinct non-Boolean cycle point and the running scales of its
/// unshifted, `Next` (`j - 1`), `Prev1` (`j + 1`) and initial `Prev2` (`j + 2`)
/// contributions after `k` low-variable binds.
struct SplitTerm {
    point: Vec<F128>,
    eq: GruenSplitEqPolynomial<F128>,
    eq_scale: F128,
    next_scale: F128,
    prev1_scale: F128,
    prev2_scale: F128,
}

impl SplitTerm {
    fn is_zero(&self) -> bool {
        self.eq_scale == ZERO
            && self.next_scale == ZERO
            && self.prev1_scale == ZERO
            && self.prev2_scale == ZERO
    }

    fn bind(&mut self, challenge: F128, coordinate: usize) -> Result<(), RoundError> {
        let p = self.point[coordinate];
        let one_p = ONE + p;
        let one_r = ONE + challenge;
        let eq_k = one_p + challenge;
        let next_eq = self.eq_scale * eq_k
            + self.next_scale * challenge * one_p
            + self.prev1_scale * one_r * p;
        let next_shift = self.next_scale * one_r * p;
        let next_prev1 = self.prev1_scale * challenge * one_p + self.prev2_scale * eq_k;
        self.eq_scale = next_eq;
        self.next_scale = next_shift;
        self.prev1_scale = next_prev1;
        self.prev2_scale = ZERO;
        bind_eq(&mut self.eq, challenge)
    }
}

/// Split-eq state for the bytecode weight polynomial across all cycle rounds.
pub(super) struct BytecodeWeightState {
    terms: Vec<SplitTerm>,
    singletons: Vec<(usize, F128)>,
}

impl BytecodeWeightState {
    pub(super) fn new(plan: &BytecodeWeightPlan) -> Result<Self, ChunkProductError> {
        let parts = plan.parts();
        let mut terms: Vec<SplitTerm> = Vec::new();
        for item in parts.points() {
            if item.ahead != 0 && (item.next || item.ahead != 2) {
                return Err(walk("unsupported bytecode weight shift"));
            }
            let slot = if let Some(slot) = terms.iter_mut().find(|t| t.point == item.point) {
                slot
            } else {
                terms.push(SplitTerm {
                    point: item.point.to_vec(),
                    eq: split_eq(item.point, None)?,
                    eq_scale: ZERO,
                    next_scale: ZERO,
                    prev1_scale: ZERO,
                    prev2_scale: ZERO,
                });
                let last = terms.len() - 1;
                &mut terms[last]
            };
            if item.next {
                slot.next_scale += item.coefficient;
            } else if item.ahead == 2 {
                slot.prev2_scale += item.coefficient;
            } else {
                slot.eq_scale += item.coefficient;
            }
        }
        terms.retain(|term| !term.is_zero());
        let mut singletons: Vec<(usize, F128)> = Vec::new();
        for &(index, coefficient) in parts.singletons() {
            if coefficient == ZERO {
                continue;
            }
            if let Some((_, scale)) = singletons.iter_mut().find(|(at, _)| *at == index) {
                *scale += coefficient;
            } else {
                singletons.push((index, coefficient));
            }
        }
        singletons.retain(|&(_, scale)| scale != ZERO);
        Ok(Self { terms, singletons })
    }

    pub(super) fn bind(&mut self, challenge: F128, coordinate: usize) -> Result<(), RoundError> {
        for term in &mut self.terms {
            term.bind(challenge, coordinate)?;
        }
        let one_r = ONE + challenge;
        for (index, scale) in &mut self.singletons {
            *scale *= if *index & 1 == 1 { challenge } else { one_r };
            *index >>= 1;
        }
        Ok(())
    }

    /// Evaluates `W(r')` after binding every cycle variable.
    pub(super) fn final_value(&self) -> F128 {
        self.terms.iter().map(|term| term.eq_scale).sum::<F128>()
            + self
                .singletons
                .iter()
                .map(|&(_, scale)| scale)
                .sum::<F128>()
    }

    /// Prepares the per-round scalar coefficients for pair evaluation and suffix sums.
    pub(super) fn round(
        &self,
        round: usize,
        block: usize,
    ) -> Result<RoundWeights<'_>, ChunkProductError> {
        let mut terms = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            if term.eq.e_in_current_len() != block {
                return Err(walk("equality blocks must agree"));
            }
            let p = term.point[round];
            let one_p = ONE + p;
            let lo_cur = term.eq_scale * one_p + term.prev1_scale * p;
            let lo_prev = term.next_scale * p;
            let lo_next = term.prev2_scale * one_p;
            let hi_cur = term.eq_scale * p + term.next_scale * one_p;
            let hi_next = term.prev1_scale * one_p + term.prev2_scale * p;
            let e_in = term.eq.e_in_current();
            let has_prev = lo_prev != ZERO;
            let has_next = lo_next != ZERO || hi_next != ZERO;
            let mut pre = Vec::with_capacity(block);
            for at in 0..block {
                let e_cur = e_in[at];
                let mut lo = lo_cur * e_cur;
                let mut hi = hi_cur * e_cur;
                if has_prev && at > 0 {
                    lo += lo_prev * e_in[at - 1];
                }
                if has_next && at + 1 < block {
                    let e_next = e_in[at + 1];
                    lo += lo_next * e_next;
                    hi += hi_next * e_next;
                }
                pre.push([lo, hi]);
            }
            terms.push(RoundTerm {
                eq: &term.eq,
                lo_cur,
                lo_prev,
                lo_next,
                hi_cur,
                hi_next,
                pre,
            });
        }
        Ok(RoundWeights {
            terms,
            singletons: &self.singletons,
            block,
        })
    }
}

struct RoundTerm<'a> {
    eq: &'a GruenSplitEqPolynomial<F128>,
    lo_cur: F128,
    lo_prev: F128,
    lo_next: F128,
    hi_cur: F128,
    hi_next: F128,
    /// Per-inner-index `[lo, hi]` weights before multiplying by `e_out[block_idx]`,
    /// absorbing `lo_prev` (for `at > 0`) and `lo_next`/`hi_next` (for `at + 1 < block`).
    pre: Vec<[F128; 2]>,
}

/// Round-scoped view of the split-eq bytecode weights.
pub(super) struct RoundWeights<'a> {
    terms: Vec<RoundTerm<'a>>,
    singletons: &'a [(usize, F128)],
    block: usize,
}

pub(super) struct BlockWeights<'a> {
    terms: BlockTerms<'a>,
    singletons: &'a [(usize, F128)],
    has_singletons: bool,
    block: usize,
    base_row: usize,
    prev_edge: F128,
    lo_next_edge: F128,
    hi_next_edge: F128,
}

enum BlockTerms<'a> {
    Inline {
        terms: [BlockTerm<'a>; INLINE_BLOCK_TERMS],
        len: usize,
    },
    Heap(Vec<BlockTerm<'a>>),
}

impl<'a> BlockTerms<'a> {
    #[inline]
    fn as_slice(&self) -> &[BlockTerm<'a>] {
        match self {
            Self::Inline { terms, len } => &terms[..*len],
            Self::Heap(terms) => terms,
        }
    }
}

#[derive(Clone, Copy)]
struct BlockTerm<'a> {
    pre: &'a [[F128; 2]],
    outer: F128,
}

impl BlockTerm<'_> {
    const EMPTY: Self = Self {
        pre: &[],
        outer: ZERO,
    };
}

impl RoundWeights<'_> {
    /// Exact sum of `[W(2p), W(2p + 1)]` over the constant suffix `prefix..pairs`.
    pub(super) fn suffix_sums(&self, prefix: usize, pairs: usize) -> [F128; 2] {
        let mut tail = [ZERO; 2];
        if prefix >= pairs {
            return tail;
        }
        for term in &self.terms {
            let s_cur = term.eq.suffix_weight(prefix);
            tail[0] += term.lo_cur * s_cur;
            tail[1] += term.hi_cur * s_cur;
            if term.lo_prev != ZERO {
                let e_in = term.eq.e_in_current();
                let e_out = term.eq.e_out_current();
                let e_last = e_in[e_in.len() - 1] * e_out[e_out.len() - 1];
                let s_prev = if prefix == 0 {
                    s_cur + e_last
                } else {
                    term.eq.suffix_weight(prefix - 1) + e_last
                };
                tail[0] += term.lo_prev * s_prev;
            }
            if term.lo_next != ZERO || term.hi_next != ZERO {
                let s_next = if prefix + 1 < pairs {
                    term.eq.suffix_weight(prefix + 1)
                } else {
                    ZERO
                };
                tail[0] += term.lo_next * s_next;
                tail[1] += term.hi_next * s_next;
            }
        }
        for &(index, scale) in self.singletons {
            if index / 2 >= prefix {
                tail[index & 1] += scale;
            }
        }
        tail
    }

    /// Pre-multiplies each term by block `block_idx`'s outer weight and boundary edges.
    pub(super) fn block<'b>(&'b self, block_idx: usize) -> BlockWeights<'b> {
        let block = self.block;
        let mut prev_edge = ZERO;
        let mut lo_next_edge = ZERO;
        let mut hi_next_edge = ZERO;
        let mut build = |term: &'b RoundTerm<'_>| -> BlockTerm<'b> {
            let e_in = term.eq.e_in_current();
            let e_out = term.eq.e_out_current();
            let outer = e_out[block_idx];
            if term.lo_prev != ZERO && block_idx > 0 {
                prev_edge += term.lo_prev * e_in[block - 1] * e_out[block_idx - 1];
            }
            if (term.lo_next != ZERO || term.hi_next != ZERO) && block_idx + 1 < e_out.len() {
                let next_val = e_in[0] * e_out[block_idx + 1];
                lo_next_edge += term.lo_next * next_val;
                hi_next_edge += term.hi_next * next_val;
            }
            BlockTerm {
                pre: &term.pre,
                outer,
            }
        };
        let terms = if self.terms.len() <= INLINE_BLOCK_TERMS {
            let mut inline = [BlockTerm::EMPTY; INLINE_BLOCK_TERMS];
            for (slot, term) in inline.iter_mut().zip(&self.terms) {
                *slot = build(term);
            }
            BlockTerms::Inline {
                terms: inline,
                len: self.terms.len(),
            }
        } else {
            BlockTerms::Heap(self.terms.iter().map(build).collect())
        };
        let base_row = block_idx * block;
        let end_row = base_row + block;
        let has_singletons = self.singletons.iter().any(|&(index, _)| {
            let pair = index / 2;
            pair >= base_row && pair < end_row
        });
        BlockWeights {
            terms,
            singletons: self.singletons,
            has_singletons,
            block,
            base_row,
            prev_edge,
            lo_next_edge,
            hi_next_edge,
        }
    }
}

impl BlockWeights<'_> {
    /// Fills `out[i]` with `[W(2*(base_row + offset + i)), W(2*(base_row + offset + i) + 1)]`.
    #[inline]
    pub(super) fn fill_tile(&self, offset: usize, out: &mut [[F128; 2]]) {
        let len = out.len();
        let terms = self.terms.as_slice();
        match terms {
            [t0] => {
                let o0 = t0.outer;
                let p0 = &t0.pre[offset..offset + len];
                for (slot, &[lo, hi]) in out.iter_mut().zip(p0) {
                    *slot = [o0 * lo, o0 * hi];
                }
            }
            [t0, t1] => {
                let (o0, o1) = (t0.outer, t1.outer);
                let p0 = &t0.pre[offset..offset + len];
                let p1 = &t1.pre[offset..offset + len];
                for (slot, (&[l0, h0], &[l1, h1])) in out.iter_mut().zip(p0.iter().zip(p1)) {
                    let mut lo = F128Accumulator::default();
                    let mut hi = F128Accumulator::default();
                    lo.fmadd(o0, l0);
                    lo.fmadd(o1, l1);
                    hi.fmadd(o0, h0);
                    hi.fmadd(o1, h1);
                    *slot = [lo.reduce(), hi.reduce()];
                }
            }
            [t0, t1, t2] => {
                let (o0, o1, o2) = (t0.outer, t1.outer, t2.outer);
                let p0 = &t0.pre[offset..offset + len];
                let p1 = &t1.pre[offset..offset + len];
                let p2 = &t2.pre[offset..offset + len];
                for (i, slot) in out.iter_mut().enumerate() {
                    let [l0, h0] = p0[i];
                    let [l1, h1] = p1[i];
                    let [l2, h2] = p2[i];
                    let mut lo = F128Accumulator::default();
                    let mut hi = F128Accumulator::default();
                    lo.fmadd(o0, l0);
                    lo.fmadd(o1, l1);
                    lo.fmadd(o2, l2);
                    hi.fmadd(o0, h0);
                    hi.fmadd(o1, h1);
                    hi.fmadd(o2, h2);
                    *slot = [lo.reduce(), hi.reduce()];
                }
            }
            _ => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let at = offset + i;
                    let mut lo = F128Accumulator::default();
                    let mut hi = F128Accumulator::default();
                    for term in terms {
                        let [pl, ph] = term.pre[at];
                        lo.fmadd(term.outer, pl);
                        hi.fmadd(term.outer, ph);
                    }
                    *slot = [lo.reduce(), hi.reduce()];
                }
            }
        }
        if offset == 0 && len > 0 {
            out[0][0] += self.prev_edge;
        }
        if offset + len == self.block && len > 0 {
            out[len - 1][0] += self.lo_next_edge;
            out[len - 1][1] += self.hi_next_edge;
        }
        if self.has_singletons {
            let row_start = self.base_row + offset;
            let row_end = row_start + len;
            for &(index, scale) in self.singletons {
                let pair = index / 2;
                if pair >= row_start && pair < row_end {
                    out[pair - row_start][index & 1] += scale;
                }
            }
        }
    }
}
