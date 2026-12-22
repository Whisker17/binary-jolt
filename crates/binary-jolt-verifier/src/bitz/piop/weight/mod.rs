//! `W(r)` in catalog-size and logarithmic work.
//!
//! On a rectangle of width `2^j`, `D_k(t) = sum_f lambda_f c_f(t)`, and each
//! slice term `scale * 2^shift * U(bits [g, g + len))` of form `f` puts
//! `scale * 2^(shift + t - a)` on local bit `t` of `[a, a + len)`. A minimal
//! signed cover writes that interval as `+-` aligned blocks
//! `[p 2^h, (p + 1) 2^h)`. On a block the term's coefficients are
//! `scale * 2^e * 2^u` for the offset `u` inside it, with
//! `e = shift + p 2^h - a`, and
//! `sum_(u < 2^h) 2^u eq(u, r_(<h)) = S_h = prod_(i<h) (1 - r_i + 2^(2^i) r_i)`,
//! so the block adds `lambda_f scale 2^e S_h eq(p, r_(h..j))` to `D_k(r)`.
//!
//! [`RectanglePlan`] is that decomposition for one catalog class and part.
//! The verifier forms each distinct `lambda_f scale 2^e` once, sums them at
//! their blocks, folds each height's blocks over `r_(h..j)` (one product per
//! node of the blocks' trie), and multiplies by `S_h`.
//! [`RectanglePlan::multiplications`] is that work, which the planner prices.
//! The plans depend only on the catalog, so `generate` derives them from it
//! and commits them as the static table `plans`: the verifier solves nothing
//! at run time.

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{ProofPrime, Residue};
use std::collections::BTreeMap;
use std::sync::Arc;

use super::claims::{eq_at_index, eq_points};
use super::layout::{columns_for_width, ClassKind, IntegerLayout, Rectangle};
use super::query::{shared_masses, times};
use crate::bitz::plan::Part;
use bigint::BigintLimbs;
use plans::PLANS;

mod bigint;
#[cfg(any(test, feature = "fixture-generation"))]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "the generator fails by panicking"
)]
mod generate;
#[cfg(feature = "fixture-generation")]
pub use generate::weight_plans;
#[rustfmt::skip]
mod plans;
#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures fail by panicking"
)]
mod tests;

/// `lambda[claim] * scale * 2^exponent`, one product unless the constant is 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Scaled {
    claim: usize,
    scale: u64,
    exponent: i64,
}

impl Scaled {
    fn is_unit(self) -> bool {
        self.scale == 1 && self.exponent == 0
    }

    /// `scale * 2^exponent` in F_q: a lifted constant, then doublings or
    /// halvings for the part of the exponent the lift cannot hold.
    fn constant<'q>(self, fq: &ProofPrime<'q>) -> Residue<'q> {
        let room = i64::from(u128::from(self.scale).leading_zeros());
        let lifted = self.exponent.clamp(0, room);
        let mut value = fq.reduce_u128(u128::from(self.scale) << lifted);
        for _ in lifted..self.exponent {
            value = fq.add(value, value);
        }
        for _ in self.exponent..0 {
            value = fq.halve(value);
        }
        value
    }
}

/// One block's value `sum (sign * mu)` over the [`Scaled`] values it carries:
/// its index `p` and `(scaled slot, signed count)` pairs.
type Leaf = (u64, &'static [(usize, i64)]);

/// The blocks of one height `h`, by index `p` in increasing order.
#[derive(Debug)]
struct Height {
    height: usize,
    leaves: &'static [Leaf],
}

/// Precomputed `D_k(r)` of one M rectangle as signed aligned blocks (module docs).
#[derive(Debug)]
pub(super) struct StaticPlan {
    log_width: usize,
    /// The F_q products of [`Self::evaluate`], counted by `generate`.
    multiplications: usize,
    scaled: &'static [Scaled],
    heights: &'static [Height],
}

impl StaticPlan {
    fn of(opcode: MOpcode, first_bit: u32, log_width: usize) -> Option<&'static Self> {
        PLANS
            .iter()
            .find(|(o, f, plan)| *o == opcode && *f == first_bit && plan.log_width == log_width)
            .map(|(_, _, plan)| plan)
    }

    fn max_height(&self) -> usize {
        self.heights.last().map_or(0, |height| height.height)
    }

    fn evaluate<'q>(
        &self,
        fq: &ProofPrime<'q>,
        lambdas: &[Residue<'q>],
        sums: &[Residue<'q>],
        r_bits: &[Residue<'q>],
    ) -> Residue<'q> {
        let mu: Vec<Residue<'q>> = self
            .scaled
            .iter()
            .map(|&s| {
                let lambda = lambdas.get(s.claim).copied().unwrap_or_else(|| fq.zero());
                if s.is_unit() {
                    lambda
                } else {
                    fq.mul(lambda, s.constant(fq))
                }
            })
            .collect();
        let mut total = fq.zero();
        let mut level: Vec<(u64, Residue<'q>)> = Vec::new();
        for height in self.heights {
            level.clear();
            level.extend(height.leaves.iter().map(|(index, terms)| {
                let value = terms.iter().fold(fq.zero(), |sum, &(slot, count)| {
                    let value = mu.get(slot).copied().unwrap_or_else(|| fq.zero());
                    (0..count.unsigned_abs()).fold(sum, |sum, _| {
                        if count > 0 {
                            fq.add(sum, value)
                        } else {
                            fq.sub(sum, value)
                        }
                    })
                });
                (*index, value)
            }));
            for &coordinate in r_bits.get(height.height..).unwrap_or_default() {
                fold(fq, &mut level, coordinate);
            }
            let root = level.first().map_or_else(|| fq.zero(), |&(_, value)| value);
            total = fq.add(
                total,
                match sums.get(height.height) {
                    Some(&sum) if height.height > 0 => fq.mul(root, sum),
                    Some(_) | None => root,
                },
            );
        }
        total
    }
}

/// `D_k(r)` plan for one rectangle of either an M or bigint class.
#[derive(Debug)]
pub(crate) struct RectanglePlan(PlanKind);

#[derive(Debug)]
enum PlanKind {
    M(&'static StaticPlan),
    Bigint(Arc<BigintLimbs>),
}

impl RectanglePlan {
    /// The plan of `kind`'s rectangle at `first_bit` of width `2^log_width`.
    pub(crate) fn of(kind: ClassKind, first_bit: u32, log_width: usize) -> Option<Self> {
        let inner = match kind {
            ClassKind::M(opcode) => {
                StaticPlan::of(opcode, first_bit, log_width).map(PlanKind::M)?
            }
            ClassKind::Bigint(class) => {
                BigintLimbs::shared(class, first_bit, log_width).map(PlanKind::Bigint)?
            }
        };
        Some(Self(inner))
    }

    /// The plan of the P1 rectangle `part` of `kind`.
    pub(crate) fn of_part(kind: ClassKind, part: Part) -> Option<Self> {
        let (first_bit, log_width) = columns_for_width(kind.logical_bits(), part)?;
        Self::of(kind, first_bit, log_width)
    }

    pub(crate) fn log_width(&self) -> usize {
        match &self.0 {
            PlanKind::M(plan) => plan.log_width,
            PlanKind::Bigint(plan) => plan.log_width(),
        }
    }

    /// The highest block, which bounds the `S_h` the plan reads.
    pub(crate) fn max_height(&self) -> usize {
        match &self.0 {
            PlanKind::M(plan) => plan.max_height(),
            PlanKind::Bigint(plan) => plan.max_height(),
        }
    }

    /// F_q products of [`Self::evaluate`].
    pub(crate) fn multiplications(&self) -> usize {
        match &self.0 {
            PlanKind::M(plan) => plan.multiplications,
            PlanKind::Bigint(plan) => plan.multiplications(),
        }
    }

    /// `D_k(r_bits)` given `sums[h] = S_h` for `h <= max_height`.
    fn evaluate<'q>(
        &self,
        fq: &ProofPrime<'q>,
        lambdas: &[Residue<'q>],
        sums: &[Residue<'q>],
        r_bits: &[Residue<'q>],
    ) -> Residue<'q> {
        match &self.0 {
            PlanKind::M(plan) => plan.evaluate(fq, lambdas, sums, r_bits),
            PlanKind::Bigint(plan) => plan.evaluate(fq, lambdas, sums, r_bits),
        }
    }
}

/// Binds the lowest coordinate of the sparse table `level` (sorted indices):
/// one product per parent, `c0 + r (c1 - c0)`, `(1 - r) c0` or `r c1`.
fn fold<'q>(fq: &ProofPrime<'q>, level: &mut Vec<(u64, Residue<'q>)>, r: Residue<'q>) {
    let mut written = 0;
    let mut read = 0;
    while let Some(&(index, low)) = level.get(read) {
        let high = level
            .get(read + 1)
            .filter(|&&(next, _)| index & 1 == 0 && next == index | 1);
        let value = match high {
            Some(&(_, high)) => fq.add(low, fq.mul(r, fq.sub(high, low))),
            None if index & 1 == 0 => fq.mul(fq.sub(fq.one(), r), low),
            None => fq.mul(r, low),
        };
        read += if high.is_some() { 2 } else { 1 };
        if let Some(slot) = level.get_mut(written) {
            *slot = (index >> 1, value);
        }
        written += 1;
    }
    level.truncate(written);
}

/// `S_h = prod_(i<h) (1 + (2^(2^i) - 1) r_i)` for `h <= height`: `2 height - 2`
/// products (`S_1 = 1 + r_0` needs none).
fn block_sums<'q>(fq: &ProofPrime<'q>, r: &[Residue<'q>], height: usize) -> Vec<Residue<'q>> {
    let mut sums = vec![fq.one()];
    for (i, &coordinate) in r.iter().take(height).enumerate() {
        let factor = if i == 0 {
            fq.add(fq.one(), coordinate)
        } else {
            let constant = fq.from_u64((1u64 << (1u32 << i)) - 1);
            fq.add(fq.one(), fq.mul(constant, coordinate))
        };
        let last = sums.last().copied().unwrap_or_else(|| fq.one());
        sums.push(if i == 0 { factor } else { fq.mul(last, factor) });
    }
    sums
}

/// `W(r)`: per block, its weight times the sum over its rectangles of the
/// rectangle's position weight `eq(r_high, offset >> log_size)`,
/// `eq(rho_records[..h], r_records)` for the tile's `h` free coordinates,
/// the fixed high record selector, and `D_k(r_bits)`. A factor over no
/// coordinate is skipped.
pub fn coefficient_at<'q>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    weights: &[Option<Residue<'q>>],
    rho: &[Residue<'q>],
    lambdas: &[Residue<'q>],
    r: &[Residue<'q>],
) -> Residue<'q> {
    if let Some(width) = layout.shared_width() {
        return shared_coefficient(fq, layout, width, rho, lambdas, r);
    }
    let mut factors = BTreeMap::new();
    let mut height = 0;
    for piece in layout.rectangles() {
        if layout.rank_start(piece.block) != 0 {
            continue;
        }
        let Some(block) = layout.blocks().get(piece.block) else {
            continue;
        };
        let Some(plan) = RectanglePlan::of(block.kind, piece.first_bit, piece.log_width) else {
            continue;
        };
        height = height.max(plan.max_height());
        let _ = factors.insert(
            (block.kind.catalog(), piece.first_bit, piece.log_width),
            (plan, fq.zero()),
        );
    }
    let sums = block_sums(fq, r, height);
    for (plan, bits) in factors.values_mut() {
        let low = r.get(..plan.log_width()).unwrap_or_default();
        *bits = plan.evaluate(fq, lambdas, &sums, low);
    }
    let mut blocks = vec![fq.zero(); layout.blocks().len()];
    for piece in layout.rectangles() {
        let Some((block, inner)) = layout
            .blocks()
            .get(piece.block)
            .zip(blocks.get_mut(piece.block))
        else {
            continue;
        };
        let key = (block.kind.catalog(), piece.first_bit, piece.log_width);
        if let Some((_, bits)) = factors.get(&key) {
            *inner = fq.add(
                *inner,
                rectangle_weight(fq, rho, r, piece, block.log_capacity, *bits),
            );
        }
    }
    blocks
        .into_iter()
        .zip(weights)
        .fold(fq.zero(), |sum, (inner, &weight)| {
            fq.add(sum, times(fq, inner, weight))
        })
}

fn shared_coefficient<'q>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    width: usize,
    rho: &[Residue<'q>],
    lambdas: &[Residue<'q>],
    r: &[Residue<'q>],
) -> Residue<'q> {
    let (bits, rows) = r.split_at(width.min(r.len()));
    let masses = shared_masses(fq, layout, rho, Some(rows));
    let plans: Vec<_> = layout
        .m_blocks()
        .map(|(opcode, _)| {
            (
                opcode,
                RectanglePlan::of_part(ClassKind::M(opcode), Part::Whole),
            )
        })
        .collect();
    let height = plans
        .iter()
        .filter_map(|(_, plan)| plan.as_ref())
        .map(RectanglePlan::max_height)
        .max();
    let sums = block_sums(fq, bits, height.unwrap_or(0));
    plans.iter().fold(fq.zero(), |sum, (opcode, plan)| {
        let Some(plan) = plan else {
            return sum;
        };
        let (local, padding) = bits.split_at(plan.log_width().min(bits.len()));
        let coefficient = plan.evaluate(fq, lambdas, &sums, local);
        let padded = if padding.is_empty() {
            coefficient
        } else {
            fq.mul(coefficient, eq_at_index(fq, padding, 0))
        };
        masses
            .get(*opcode as usize)
            .map_or(sum, |&mass| fq.add(sum, fq.mul(padded, mass)))
    })
}

fn rectangle_weight<'q>(
    fq: &ProofPrime<'q>,
    rho: &[Residue<'q>],
    r: &[Residue<'q>],
    rectangle: &Rectangle,
    log_capacity: usize,
    value: Residue<'q>,
) -> Residue<'q> {
    let rest = r
        .get(rectangle.log_width.min(r.len())..)
        .unwrap_or_default();
    let (r_records, r_high) = rest.split_at(log_capacity.min(rest.len()));
    let rho_records = rho.get(..log_capacity).unwrap_or_default();
    let records = (!r_records.is_empty()).then(|| eq_points(fq, rho_records, r_records));
    let position = (!r_high.is_empty())
        .then(|| eq_at_index(fq, r_high, rectangle.offset >> rectangle.log_size));
    times(fq, times(fq, value, records), position)
}
