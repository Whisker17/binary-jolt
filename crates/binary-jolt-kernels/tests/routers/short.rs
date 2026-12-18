use binary_jolt_kernels::router::shape::{
    RouteEntry, RouterShapeRequest, SelectorFactor, WordSource,
};
use binary_jolt_kernels::router::short::RouterShortCore;
use jolt_field::F128;

use super::definition::{short_relation, Definition};
use super::fixtures::{routed_shapes, shape, synthetic, tiny_shape, tiny_trace};
use crate::support::proof::Batch;
use crate::support::relation::Run;
use crate::support::{equalities, point, rng, ONE, ZERO};

/// `(fold, idle·weight)` per shape from the leaf values of [`short_relation`].
fn terminal(leaf_values: &[F128]) -> Vec<(F128, F128)> {
    let (shapes, _) = leaf_values.as_chunks::<3>();
    shapes
        .iter()
        .map(|&[idle, weight, fold]| (fold, idle * weight))
        .collect()
}

/// Checks the input claim, every round and the terminal values.
pub(super) fn check_short(core: &mut RouterShortCore, run: &Run) {
    assert_eq!(core.input_claim(), run.claim);
    run.check(core);
    assert_eq!(core.final_values().unwrap(), terminal(&run.leaf_values));
}

// keep: (c) the seventeen-slot sum equals its definition, verifies and rejects a changed round
#[test]
fn seventeen_slots_prove_and_verify() {
    let mut rng = rng(1401);
    let source = synthetic(5, 8, 1401);
    let shapes = routed_shapes(&mut rng);
    let (r_cycle, x) = (point(5, &mut rng), point(17, &mut rng));
    let w = point(10, &mut rng);
    let folds = Definition::new(source.as_ref(), &shapes, &r_cycle, &x).folds;
    let relation = short_relation(&shapes, &w, &folds);
    assert_eq!(relation.rounds(), 17);
    let mut core = RouterShortCore::with_output_weights(&shapes, &equalities(&w), folds).unwrap();
    let proved = Batch::new(vec![(&relation, F128::from_raw(97))]).check(&mut [&mut core]);
    let expected = terminal(&relation.leaf_values(&proved.challenges));
    assert_eq!(core.final_values().unwrap(), expected);
}

// keep: (c) disjoint fold and route supports keep their cross terms and final weights
#[test]
fn disjoint_fold_and_route_supports() {
    let routed_from = |source| {
        shape(RouterShapeRequest {
            slots: 17,
            log_outputs: 5,
            route: (0..17)
                .map(|column| RouteEntry {
                    column,
                    source,
                    selector: 0,
                })
                .collect(),
            sources: vec![WordSource::Trace(0)],
            factors: vec![SelectorFactor {
                column: 0,
                slots: vec![],
            }],
            word_slots: vec![],
        })
    };
    let shapes = [1, 13].map(routed_from);
    let mut folds = vec![vec![ZERO; 64]; 2];
    folds[0][0] = F128::from_raw(7);
    folds[0][2] = F128::from_raw(9);
    let mut x = vec![ZERO; 17];
    x[0] = ONE;
    for (bit, value) in x.iter_mut().enumerate().take(6).skip(1) {
        *value = F128::from_raw(bit as u128 + 11);
    }
    let run = short_relation(&shapes, &[ZERO; 5], &folds).run(&x);
    assert_eq!(run.claim, ZERO);
    assert_ne!(run.messages[0].coefficients()[2], ZERO);
    for (fold, weight) in terminal(&run.leaf_values) {
        assert_eq!(fold, ZERO);
        assert_ne!(weight, ZERO);
    }
    let weights = equalities(&[ZERO; 5]);
    let mut core = RouterShortCore::with_output_weights(&shapes, &weights, folds).unwrap();
    check_short(&mut core, &run);
}

// keep: (c) an idle slot bound to one zeroes the final weight
#[test]
fn idle_slot_bound_to_one() {
    let mut rng = rng(1404);
    let source = tiny_trace(&[7, 11, 17, 23, 31, 41, 43, 53], |_| true);
    let shapes = [tiny_shape(WordSource::Trace(0), 7)];
    let r_cycle = [F128::from_raw(83), ZERO, ONE];
    let mut x = point(7, &mut rng);
    x[6] = ONE;
    let folds = Definition::new(source.as_ref(), &shapes, &r_cycle, &x).folds;
    let run = short_relation(&shapes, &[], &folds).run(&x);
    assert_eq!(terminal(&run.leaf_values)[0].1, ZERO);
    let mut core = RouterShortCore::with_output_weights(&shapes, &[ONE], folds).unwrap();
    check_short(&mut core, &run);
}
