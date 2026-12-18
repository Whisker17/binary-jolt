use std::mem::{size_of, size_of_val};
use std::sync::Arc;

use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::par::CycleChunks;
use binary_jolt_kernels::router::claims::claims_pass;
use binary_jolt_kernels::router::cycle::{RouterCycleRecipe, RoutersCycleCore};
use binary_jolt_kernels::router::lift::source_lift_deferred;
use binary_jolt_kernels::router::shape::{synthetic_router_shapes, RouterShape};
use binary_jolt_kernels::router::short::RouterShortCore;
use binary_jolt_kernels::source::ValidatedTrace;
use jolt_field::F128;
use jolt_sumcheck::ProveRounds;
use rayon::ThreadPool;

use super::definition::short_relation;
use super::fixtures::{
    all_slots, check_group, drive_group, routed_shapes, select, synthetic, zero_claims, Instance,
};
use super::short::check_short;
use crate::support::allocator::{
    drain_drops, with_allocation_pool, AllocationAllowance, AllocationMeasurement,
    CountingAllocator, RAYON_WORKER_ALLOWANCE,
};
use crate::support::trace::optional_group;
use crate::support::{equalities, on_pool, point, rng, POOLS, ZERO};

const TRACE_WORDS: [usize; 6] = [0, 1, 2, 3, 4, 5];

// keep: (c) the whole pipeline equals its definition over two and four cycle chunks on every pool
#[test]
fn multi_chunk_pipeline() {
    let mut rng = rng(1406);
    for log_t in [13, 14] {
        assert_eq!(
            CycleChunks::new(log_t, 0).unwrap().ranges().len(),
            1 << (log_t - 12)
        );
        let source = synthetic(log_t, 1 << (log_t - 2), 1406);
        let shapes = routed_shapes(&mut rng);
        let (r_cycle, x) = (point(log_t, &mut rng), point(17, &mut rng));
        let (r_prime, w) = (point(log_t, &mut rng), point(10, &mut rng));
        let instance = Instance::new(&source, &shapes, &r_cycle, &x);
        let short = short_relation(&shapes, &w, &instance.definition.folds).run(&x);
        let runs = instance.runs(&r_prime);
        let mut selection = all_slots(shapes.len());
        selection.reverse();
        for threads in POOLS {
            on_pool(threads, || {
                let folds = instance.check_fold();
                let mut core =
                    RouterShortCore::with_output_weights(&shapes, &equalities(&w), folds).unwrap();
                check_short(&mut core, &short);
                let (mut core, lifts) = instance.core();
                assert_eq!(lifts.word_indices(), TRACE_WORDS);
                check_group(&mut core, &selection, &runs);
                assert_eq!(core.configured_recipe(), Ok(RouterCycleRecipe::Weighted));
                instance.check_claims(&lifts, &TRACE_WORDS, &r_prime);
            });
        }
    }
}

/// Checks the allocations of seventeen short rounds and their release.
fn check_short_allocations(pool: &ThreadPool, shapes: &[RouterShape], x: &[F128]) {
    let AllocationAllowance { allocs, bytes } = RAYON_WORKER_ALLOWANCE;
    let baseline = CountingAllocator::live_bytes();
    let folds = shapes.iter().map(|shape| vec![ZERO; shape.fold_len()]);
    let mut short =
        RouterShortCore::with_output_weights(shapes, &equalities(&[ZERO; 10]), folds.collect())
            .unwrap();
    let mut claim = ZERO;
    let measurement = AllocationMeasurement::begin();
    for round in 0..17_usize {
        let bind = round.checked_sub(1).map(|previous| x[previous]);
        claim = short
            .prove_round(bind, round, claim)
            .unwrap()
            .evaluate(x[round]);
    }
    short.finish_rounds(x[16]).unwrap();
    let stats = measurement.finish();
    assert!(stats.allocs <= 16 * 17 + 64 + allocs);
    drop(short);
    drain_drops(pool);
    let released = CountingAllocator::live_bytes();
    assert!(
        released <= baseline + bytes,
        "{released} bytes over {baseline}"
    );
}

// keep: (a) lift, cycle, claims and short allocations do not grow with the chunk count, and are released
#[test]
fn allocation_bounds_through_thirty_two_chunks() {
    with_allocation_pool(1, |pool| pool.install(|| check_allocations(pool)));
}

fn check_allocations(pool: &ThreadPool) {
    // One worker, so one worker's allowance.
    let AllocationAllowance { allocs, bytes } = RAYON_WORKER_ALLOWANCE;
    let mut rng = rng(1407);
    let shapes = synthetic_router_shapes().unwrap();
    let x = point(17, &mut rng);
    // Messages recover q(1) from the claim, so any claim drives the same passes.
    let inputs = zero_claims(&all_slots(shapes.len()));
    // A growth budget per added round, not an exact count of a round's
    // allocations: one jobs vector and eight dense selector binds (whose
    // parallel form builds a jobs vector of its own, jolt-poly `dense.rs`),
    // plus the weighted recipe's message coefficient and polynomial
    // vectors, or the general recipe's for each selected member and at
    // most one growth of their weighted sum per member.
    let recipes = [
        (RouterCycleRecipe::Weighted, 5, 1 + 8 + 2),
        (RouterCycleRecipe::General, 4, 1 + 8 + 3 * 4),
    ];
    let mut first_flat = [None; 2];
    let mut first_cycle = [None; 2];
    for log_t in [8, 14, 19] {
        let source = synthetic(log_t, 1 << (log_t - 2), 1407);
        let trace = Arc::new(ValidatedTrace::new(Arc::clone(&source)).unwrap());
        let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
        let (r_cycle, challenges) = (point(log_t, &mut rng), point(log_t, &mut rng));
        let chunks = |binds| CycleChunks::new(log_t, binds).unwrap().ranges().len();
        if log_t == 19 {
            assert!(chunks(0) >= 32 && chunks(1) >= 32);
        }
        let mut check_flat = |pass: usize, actual: usize| {
            let first = *first_flat[pass].get_or_insert(actual);
            assert!(
                actual <= 256 + allocs && actual <= first + allocs,
                "pass {pass} allocates {actual} times at log_t={log_t}, first {first}"
            );
        };
        let lift = || {
            let (deferred, lifts) = source_lift_deferred(&trace, &shapes, &x, |_| true).unwrap();
            (deferred.materialize_tables(), lifts)
        };
        drop(lift());
        let baseline = CountingAllocator::live_bytes();
        let measurement = AllocationMeasurement::begin();
        let (sources, lifts) = lift();
        let stats = measurement.finish();
        check_flat(0, stats.allocs);
        assert_eq!(lifts.word_indices(), TRACE_WORDS);
        let tables = sources.iter().chain(lifts.tables());
        let outputs = sources.capacity() * size_of::<Vec<F128>>()
            + size_of_val(lifts.tables())
            + size_of_val(lifts.word_indices())
            + tables
                .map(|table| table.capacity() * size_of::<F128>())
                .sum::<usize>();
        assert!((outputs..=outputs + bytes).contains(&stats.final_bytes));

        for (case, (recipe, selected, per_round)) in recipes.into_iter().enumerate() {
            let group = optional_group(&source, RoutersCycleCore::columns(&shapes));
            let mut core =
                RoutersCycleCore::new(group, &shapes, &r_cycle, &x, sources.clone()).unwrap();
            let mut members = select(&core, &all_slots(selected));
            let measurement = AllocationMeasurement::begin();
            let messages = drive_group(&mut core, &mut members, &inputs[..selected], &challenges);
            let stats = measurement.finish();
            drop(messages);
            assert_eq!(core.configured_recipe(), Ok(recipe));
            if log_t < 14 {
                continue;
            }
            let pass_chunks: usize = (1..=log_t).map(chunks).sum();
            let (first_log_t, first_allocs, first_chunks) =
                *first_cycle[case].get_or_insert((log_t, stats.allocs, pass_chunks));
            let growth = per_round * (log_t - first_log_t) + allocs;
            assert!(log_t == first_log_t || pass_chunks - first_chunks > growth);
            assert!(
                stats.allocs <= first_allocs + growth,
                "{recipe:?} allocates {} times at log_t={log_t}, first {first_allocs}",
                stats.allocs
            );
        }
        drop(sources);

        let claims = || claims_pass(&trace, &lifts, &TRACE_WORDS, &plan, &challenges).unwrap();
        drop(claims());
        let measurement = AllocationMeasurement::begin();
        let output = claims();
        let stats = measurement.finish();
        check_flat(1, stats.allocs);
        let outputs = (output.trace_words.capacity()
            + output.bytecode_words.capacity()
            + output.row_weights.capacity())
            * size_of::<F128>();
        let geometry = CycleChunks::new(log_t, 0).unwrap();
        let half_entries = (1 << geometry.low_bits()) + (1 << geometry.high_bits());
        let scratch = ((1 << log_t) + half_entries) * size_of::<F128>()
            + TRACE_WORDS.len() * size_of::<&[F128]>();
        assert!(stats.peak_bytes <= outputs + scratch + bytes);
        assert!((outputs..=outputs + bytes).contains(&stats.final_bytes));
        drop(output);
        drop(lifts);
        // LazyFoldedRa queues destruction at its fourth bind; this one-worker
        // pool must finish that owned work before checking released capacities.
        drain_drops(pool);
        let released = CountingAllocator::live_bytes();
        assert!(
            (baseline..=baseline + bytes).contains(&released),
            "log_t={log_t}: {released} bytes over {baseline}"
        );
    }
    check_short_allocations(pool, &shapes, &x);
}
