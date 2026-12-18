//! Output columns gathered from complete router folds.

use crate::support::allocator::{AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE};
use crate::support::shape::{selector, source_word};
use crate::support::{allocation_tests, assert_live, equality, on_pool, point, rng, POOLS, ZERO};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::router::fold::{fold_pass, FoldLayout};
use binary_jolt_kernels::router::routed_columns;
use binary_jolt_kernels::router::shape::{
    synthetic_router_shapes, RouteEntry, RouterError, RouterShape, RouterShapeRequest,
};
use binary_jolt_kernels::source::{CycleSource, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::{Field, F128};
use rayon::ThreadPool;
use std::mem::size_of;
use std::sync::Arc;

/// `base` with another output domain and route.
fn reroute(base: &RouterShape, log_outputs: usize, route: Vec<RouteEntry>) -> RouterShape {
    RouterShape::new(RouterShapeRequest {
        slots: base.slots(),
        sources: base.sources().to_vec(),
        factors: base.factors().to_vec(),
        word_slots: base.word_slots().to_vec(),
        log_outputs,
        route,
    })
    .unwrap()
}

struct Fixture {
    trace: Arc<ValidatedTrace<SyntheticTrace>>,
    shapes: Vec<RouterShape>,
    point: Vec<F128>,
}

impl Fixture {
    /// Each shape routes random entries, one set bit of every early source word, and
    /// an odd number of set bits from one word into a single output column.
    fn new(log_t: usize) -> Self {
        let source = Arc::new(
            SyntheticTrace::new(SynthProfile::AllRows, log_t, 1 << (log_t - 2), 812).unwrap(),
        );
        let mut rng = rng(1182);
        let bases = synthetic_router_shapes().unwrap();
        let shapes = bases.iter().enumerate().map(|(shape_index, base)| {
            let last_column = (1 << base.log_outputs()) - 1;
            let mut route: Vec<_> = (0..48)
                .map(|_| {
                    let raw = F128::random(&mut rng).to_raw();
                    RouteEntry {
                        column: raw as usize & last_column,
                        source: (raw >> 32) as usize & (64 * base.sources().len() - 1),
                        selector: (raw >> 64) as usize & (base.selectors() - 1),
                    }
                })
                .collect();
            let mut long_route = false;
            for cycle in 0..source.cycles().min(8) {
                let Some(selector) = selector(source.as_ref(), base, cycle) else {
                    continue;
                };
                for (word, entry) in base.sources().iter().enumerate() {
                    let bits = source_word(source.as_ref(), entry, cycle);
                    if bits == 0 {
                        continue;
                    }
                    let lowest = bits.trailing_zeros() as usize;
                    route.push(RouteEntry {
                        column: 64 * cycle + word,
                        source: 64 * word + lowest,
                        selector,
                    });
                    if !long_route {
                        let even = bits.count_ones() % 2 == 0;
                        let routed = (0..64).filter(|&bit| !even || bit != lowest);
                        route.extend(routed.map(|bit| RouteEntry {
                            column: last_column - shape_index,
                            source: 64 * word + bit,
                            selector,
                        }));
                        long_route = true;
                    }
                }
            }
            reroute(base, base.log_outputs(), route)
        });
        Self {
            shapes: shapes.collect(),
            trace: Arc::new(ValidatedTrace::new(source).unwrap()),
            point: point(log_t, &mut rng),
        }
    }

    fn folds(&self) -> Vec<Vec<F128>> {
        let plan = ScatterPlan::new(self.trace.clone()).unwrap();
        let layout =
            FoldLayout::new(&self.trace, &self.shapes, &vec![vec![]; self.shapes.len()]).unwrap();
        fold_pass(&self.trace, &self.shapes, &self.point, &plan, &layout, &[])
            .unwrap()
            .folds
    }

    /// The equality weight of every cycle whose selector and source bit match a route.
    fn expected(&self) -> Vec<F128> {
        let source = self.trace.source().as_ref();
        let mut output = vec![ZERO; 1 << self.shapes[0].log_outputs()];
        for cycle in 0..source.cycles() {
            let weight = equality(&self.point, cycle);
            for shape in &self.shapes {
                let Some(selector) = selector(source, shape, cycle) else {
                    continue;
                };
                for entry in shape.route() {
                    let bits = source_word(source, &shape.sources()[entry.source / 64], cycle);
                    if selector == entry.selector && bits & (1 << (entry.source % 64)) != 0 {
                        output[entry.column] += weight;
                    }
                }
            }
        }
        output
    }
}

// keep: (c) five complete folds route to the direct cycle sum, and empty routes to zero
#[test]
fn matches_cycle_sum() {
    let unrouted = synthetic_router_shapes().unwrap();
    for log_t in [3, 8] {
        let fixture = Fixture::new(log_t);
        let expected = fixture.expected();
        assert_ne!(*expected.last().unwrap(), ZERO);
        for threads in POOLS {
            on_pool(threads, || {
                let folds = fixture.folds();
                assert_eq!(routed_columns(&fixture.shapes, &folds).unwrap(), expected);
                assert_eq!(
                    routed_columns(&unrouted, &folds).unwrap(),
                    vec![ZERO; expected.len()]
                );
            });
        }
    }
}

// keep: (e) missing folds, a short fold and unequal output domains return typed errors
#[test]
fn rejects_malformed_folds() {
    let shapes = synthetic_router_shapes().unwrap();
    let folds: Vec<_> = shapes
        .iter()
        .map(|shape| vec![ZERO; shape.fold_len()])
        .collect();
    let mut short = folds.clone();
    let fold_len = shapes[2].fold_len();
    short[2].truncate(fold_len / 2);
    let base = &shapes[0];
    let wider = [base.clone(), reroute(base, base.log_outputs() + 1, vec![])];
    let length = |table, expected, actual| RouterError::TableLength {
        table,
        expected,
        actual,
    };
    for (shapes, folds, expected) in [
        (&shapes[..0], &folds[..0], RouterError::EmptyShapes),
        (&shapes[..], &folds[..4], length("router folds", 5, 4)),
        (
            &shapes[..],
            &short[..],
            length("router fold", fold_len, fold_len / 2),
        ),
        (
            &wider[..],
            &vec![folds[0].clone(); 2][..],
            length("router output domain", 1024, 2048),
        ),
    ] {
        assert_eq!(routed_columns(shapes, folds), Err(expected));
    }
}

fn check_allocations(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    let (dimensions, allowance) = match threads {
        1 => ([8, 14], 0),
        _ => ([13, 19], RAYON_WORKER_ALLOWANCE.allocs * threads),
    };
    pool.install(|| {
        let counts = dimensions.map(|log_t| {
            let fixture = Fixture::new(log_t);
            let folds = fixture.folds();
            let device = CountingAllocator::live_bytes();
            let measurement = AllocationMeasurement::begin();
            let output = routed_columns(&fixture.shapes, &folds).unwrap();
            let stats = measurement.finish();
            assert!(stats.allocs <= 16 + allowance);
            let bytes = output.capacity() * size_of::<F128>();
            assert!(
                (bytes..=bytes + RAYON_WORKER_ALLOWANCE.bytes * threads)
                    .contains(&stats.final_bytes),
                "retained {} bytes for {bytes} output bytes, peak {}",
                stats.final_bytes,
                stats.peak_bytes
            );
            drop(output);
            assert_live(device, threads);
            stats.allocs
        });
        assert!(counts[1] <= counts[0] + allowance);
    });
}

// keep: (a) allocations do not grow with the cycle count, and only the output remains
allocation_tests! {
    allocations => check_allocations;
}
