//! The router's defining sums, read from a source one cycle at a time.

use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::router::shape::RouterShape;
use binary_jolt_kernels::source::CycleSource;
use jolt_field::F128;

use crate::support::relation::Relation;
use crate::support::shape::{selector, source_word, table_index};
use crate::support::{equalities, equality, weighted_bits, ONE, ZERO};

/// `eq(point, cycle)` summed over the cycles that fetch each bytecode row.
pub(super) fn row_weights(source: &impl CycleSource, point: &[F128]) -> Vec<F128> {
    let mut rows = vec![ZERO; source.bytecode_rows()];
    for (cycle, weight) in equalities(point).into_iter().enumerate() {
        rows[source.bytecode_index(cycle)] += weight;
    }
    rows
}

pub(super) struct Definition {
    /// `Fold[source, selector] = Σ_j eq(r_cycle, j)·bit·[selector at j]`, per shape.
    pub(super) folds: Vec<Vec<F128>>,
    /// One member per shape, with leaves `[eq, source, factors...]`.
    pub(super) cycle: Vec<Relation>,
}

impl Definition {
    pub(super) fn new(
        source: &impl CycleSource,
        shapes: &[RouterShape],
        r_cycle: &[F128],
        x: &[F128],
    ) -> Self {
        let cycle_weights = equalities(r_cycle);
        let bit_weights = equalities(&x[..6]);
        let at = |slots: &[usize]| -> Vec<F128> { slots.iter().map(|&slot| x[slot]).collect() };
        let (mut folds, mut cycle) = (Vec::new(), Vec::new());
        for shape in shapes {
            let word_weights = equalities(&at(shape.word_slots()));
            let mut fold = vec![ZERO; shape.fold_len()];
            let mut lifted = vec![ZERO; source.cycles()];
            for (j, &weight) in cycle_weights.iter().enumerate() {
                let selector = selector(source, shape, j);
                for (index, word) in shape.sources().iter().enumerate() {
                    let word = source_word(source, word, j);
                    lifted[j] += word_weights[index] * weighted_bits(&bit_weights, word);
                    if let Some(selector) = selector {
                        for bit in (0..64).filter(|bit| (word >> bit) & 1 != 0) {
                            fold[table_index(shape, bit + 64 * index, selector)] += weight;
                        }
                    }
                }
            }
            let mut leaves = vec![cycle_weights.clone(), lifted];
            leaves.extend(shape.factors().iter().map(|factor| {
                let weights = equalities(&at(&factor.slots));
                (0..source.cycles())
                    .map(|j| {
                        source
                            .digit(factor.column, j)
                            .map_or(ZERO, |digit| weights[digit])
                    })
                    .collect()
            }));
            let member = Relation::product(leaves);
            let occupied: Vec<_> = shape.slot_map().iter().map(|&(slot, _)| slot).collect();
            assert_eq!(mle_at(&fold, &at(&occupied)).unwrap(), member.claim());
            folds.push(fold);
            cycle.push(member);
        }
        Self { folds, cycle }
    }
}

/// `Σ_shape Idle·W·Fold` over every slot, with leaves `[idle, W, fold]` per shape.
pub(super) fn short_relation(shapes: &[RouterShape], w: &[F128], folds: &[Vec<F128>]) -> Relation {
    let vertices = 0..1_usize << shapes[0].slots();
    let mut leaves = Vec::new();
    for (shape, fold) in shapes.iter().zip(folds) {
        let mut weights = vec![ZERO; shape.fold_len()];
        for entry in shape.route() {
            weights[table_index(shape, entry.source, entry.selector)] += equality(w, entry.column);
        }
        let occupied = |vertex: usize| {
            let slots = shape.slot_map().iter().enumerate();
            slots.fold(0, |index, (bit, &(slot, _))| {
                index | (((vertex >> slot) & 1) << bit)
            })
        };
        let idle = |vertex: usize| {
            let clear = |&slot: &usize| (vertex >> slot) & 1 == 0;
            if shape.idle_slots().iter().all(clear) {
                ONE
            } else {
                ZERO
            }
        };
        leaves.push(vertices.clone().map(idle).collect());
        leaves.push(vertices.clone().map(|v| weights[occupied(v)]).collect());
        leaves.push(vertices.clone().map(|v| fold[occupied(v)]).collect());
    }
    Relation::new(leaves, 2, |values| {
        let (shapes, _) = values.as_chunks::<3>();
        shapes
            .iter()
            .map(|[idle, weight, fold]| *idle * *weight * *fold)
            .sum()
    })
}
