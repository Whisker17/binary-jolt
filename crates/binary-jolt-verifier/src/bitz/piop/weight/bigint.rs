//! Aligned limb decomposition of a bigint rectangle's weight.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use crate::bitz::plan::BIGINT_CLASSES;

use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::{FormTerm, Operand};
use binary_jolt_integer::{ProofPrime, Residue};

use super::super::claims::{claim_index, eq_at_index, equation_form, InField, Side};

/// Aligned dyadic chunks cover the form slices within a rectangle. The chunk
/// boundaries are independent of the sampled prime.
#[derive(Debug)]
pub(super) struct BigintLimbs {
    log_width: usize,
    first: u32,
    height: usize,
    products: usize,
    limbs: BTreeMap<(usize, u32, usize), Vec<FormTerm>>,
}

impl BigintLimbs {
    // The planner prices the same catalogue limbs that verification evaluates.
    // Each dyadic part has a distinct width. Other offsets use the full builder.
    pub(super) fn shared(class: &BigintClass, first: u32, log_width: usize) -> Option<Arc<Self>> {
        const WIDTHS: usize = 13;
        static PLANS: [[OnceLock<Arc<BigintLimbs>>; WIDTHS]; BIGINT_CLASSES] =
            [const { [const { OnceLock::new() }; WIDTHS] }; BIGINT_CLASSES];
        let build = || Self::new(class, first, log_width).map(Arc::new);
        let Some(slot) = PLANS
            .get(class.ordinal())
            .and_then(|row| row.get(log_width))
        else {
            return build();
        };
        if let Some(plan) = slot.get() {
            if plan.first == first {
                return Some(Arc::clone(plan));
            }
            return build();
        }
        let plan = build()?;
        drop(slot.set(Arc::clone(&plan)));
        Some(plan)
    }

    fn new(class: &BigintClass, first: u32, log_width: usize) -> Option<Self> {
        let end = first.checked_add(1u32.checked_shl(log_width as u32)?)?;
        let mut limbs = BTreeMap::<_, Vec<_>>::new();
        for (slot, equation) in class.equations().iter().enumerate() {
            for side in Side::ALL {
                let claim = claim_index(slot, side);
                let form = equation_form(equation, side)?;
                for &term in form.terms() {
                    if let Operand::Slice { view, lo, len } = term.operand {
                        let view = class.views().get(view)?;
                        let start = view.offset.checked_add(lo)?;
                        let stop = start.checked_add(len)?;
                        if start >= end || stop <= first {
                            continue;
                        }
                        if len > u64::BITS || lo.checked_add(len)? > view.width {
                            return None;
                        }
                        let mut bit = start.max(first);
                        let limit = stop.min(end);
                        while bit < limit {
                            let local = bit - first;
                            let height = (limit - bit).ilog2().min(local.trailing_zeros());
                            let shifted = FormTerm {
                                shift: term.shift.checked_add(bit - start)?,
                                ..term
                            };
                            limbs
                                .entry((claim, local >> height, height as usize))
                                .or_default()
                                .push(shifted);
                            bit += 1 << height;
                        }
                    }
                }
            }
        }
        let height = limbs.keys().map(|&(_, _, h)| h).max().unwrap_or(0);
        // Batch each coefficient, evaluate its position and apply the block sum.
        let products = limbs
            .keys()
            .map(|&(_, _, h)| 1 + log_width - h + usize::from(h > 0))
            .sum();
        Some(Self {
            log_width,
            first,
            height,
            products,
            limbs,
        })
    }

    pub(super) fn log_width(&self) -> usize {
        self.log_width
    }

    pub(super) fn max_height(&self) -> usize {
        self.height
    }

    pub(super) fn multiplications(&self) -> usize {
        self.products
    }

    pub(super) fn evaluate<'q>(
        &self,
        fq: &ProofPrime<'q>,
        lambdas: &[Residue<'q>],
        sums: &[Residue<'q>],
        r: &[Residue<'q>],
    ) -> Residue<'q> {
        let field = InField(fq);
        self.limbs
            .iter()
            .fold(fq.zero(), |sum, (&(claim, position, height), terms)| {
                let lambda = lambdas.get(claim).copied().unwrap_or_else(|| fq.zero());
                let coefficient = terms.iter().fold(fq.zero(), |value, term| {
                    fq.add(value, field.coefficient(term))
                });
                let mut value = fq.mul(lambda, coefficient);
                let position_bits = r.get(height..).unwrap_or_default();
                if !position_bits.is_empty() {
                    value = fq.mul(value, eq_at_index(fq, position_bits, u64::from(position)));
                }
                if let Some(&limb) = sums.get(height).filter(|_| height > 0) {
                    value = fq.mul(value, limb);
                }
                fq.add(sum, value)
            })
    }
}
