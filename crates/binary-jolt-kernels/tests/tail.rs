//! The tail batch over one trace: the bytecode and RAM chunk products and the
//! sheet reduction, then the column pass at the batch's point.

use crate::chunk_product::{Case, Weight};
use crate::column_pass::column_values;
use crate::support::allocator::{
    drain_drops, with_allocation_pool, AllocationMeasurement, AllocationStats, CountingAllocator,
    RAYON_WORKER_ALLOWANCE,
};
use crate::support::matrix::{bit_tables, bit_weights};
use crate::support::proof::{Batch, ReverseRounds};
use crate::support::relation::Relation;
use crate::support::{allocation_tests, equalities, equality, on_pool, point, rng};
use crate::support::{ONE, POOLS, ZERO};
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_kernels::chunk_product::{combined_weight, ChunkWeightTerm};
use binary_jolt_kernels::column_pass::column_pass;
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::reduction::{g_pass_digits, ReductionCore, ReductionLeg};
use binary_jolt_kernels::source::{PrepareRequest, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::{Field, F128};
use jolt_sumcheck::{ProveRounds, RoundScheduler, SequentialRounds};
use rayon::ThreadPool;
use std::sync::Arc;

struct Tail {
    trace: ValidatedTrace<SyntheticTrace>,
    products: [Case; 2],
    /// Sheet column weights over the direct columns, the variant columns and Inc.
    weights: Vec<Vec<F128>>,
    legs: Vec<ReductionLeg>,
    /// The reduction leaves `G_i[j] = sum_y weights[i][y] Bits[y, j]`.
    sheets: Vec<Vec<F128>>,
}

impl Tail {
    fn new(log_t: usize) -> Self {
        let source = SyntheticTrace::new(SynthProfile::Local, log_t, 256, 0x7a11).unwrap();
        let request = PrepareRequest {
            present: vec![(0..5).collect(), (5..10).collect()],
            optional: vec![],
        };
        let (trace, groups) = ValidatedTrace::prepare(Arc::new(source), request).unwrap();
        let mut rng = rng(0x7a11_5eed);
        let [bytecode, ram]: [_; 2] = groups.present.try_into().unwrap();
        let mut product = |group, count: usize, next: bool| {
            let terms = (0..count)
                .map(|term| {
                    let (coefficient, point) = (F128::random(&mut rng), point(log_t, &mut rng));
                    if next && term + 1 == count {
                        ChunkWeightTerm::Next { coefficient, point }
                    } else {
                        ChunkWeightTerm::Eq { coefficient, point }
                    }
                })
                .collect();
            let points = (0..5).map(|_| point(4, &mut rng)).collect();
            Case::new(group, points, Weight::Dense, terms)
        };
        let products = [product(bytecode, 5, true), product(ram, 2, false)];
        let weights = bit_weights(&mut rng);
        let sheets = bit_tables(trace.source().rows(), &weights);
        let legs = sheets
            .iter()
            .enumerate()
            .map(|(table, sheet)| {
                let point = point(log_t, &mut rng);
                let terms = sheet.iter().enumerate();
                ReductionLeg {
                    table,
                    coefficient: F128::random(&mut rng),
                    claim: terms.map(|(j, &value)| equality(&point, j) * value).sum(),
                    point,
                }
            })
            .collect();
        Self {
            trace,
            products,
            weights,
            legs,
            sheets,
        }
    }

    /// `sum_i c_i G_i(j) eq(r_i, j)`.
    fn reduction(&self) -> Relation {
        let points = self.legs.iter().map(|leg| equalities(&leg.point));
        let leaves = self.sheets.iter().cloned().chain(points).collect();
        let coefficients: Vec<_> = self.legs.iter().map(|leg| leg.coefficient).collect();
        Relation::new(leaves, 2, move |values| {
            let (sheets, equalities) = values.split_at(coefficients.len());
            let terms = coefficients.iter().zip(sheets).zip(equalities);
            terms.map(|((&c, &sheet), &eq)| c * sheet * eq).sum()
        })
    }

    fn reduction_core(&self) -> ReductionCore {
        let map = SyntheticTrace::column_map();
        let tables = g_pass_digits(&self.trace, &map, &self.weights).unwrap();
        assert_eq!(tables, self.sheets);
        ReductionCore::new(tables, self.legs.clone()).unwrap()
    }
}

// keep: (c) one batch on each pool and in each member order, whose terminal values are
// combinations of the sheet columns that open the committed bits
#[test]
fn batch_reduces_to_the_sheet_columns() {
    for log_t in [1, 2, 8, 13, 14] {
        let tail = Tail::new(log_t);
        let reduction = tail.reduction();
        let batch = Batch::new(vec![
            (&tail.products[0].relation, F128::from_raw(71)),
            (&tail.products[1].relation, F128::from_raw(97)),
            (&reduction, F128::from_raw(113)),
        ]);
        // `Bits` flattened with the column index low, and a point of its column variables.
        let rho = point(8, &mut rng(0x7a11_b175));
        let bits: Option<Vec<_>> = (log_t <= 8).then(|| {
            let rows = tail.trace.source().rows().iter();
            rows.flat_map(|row| (0..SHEET_COLUMNS).map(move |y| (row[y / 64] >> (y % 64)) & 1))
                .map(|bit| F128::from_raw(bit.into()))
                .collect()
        });
        let check = |scheduler: &mut dyn RoundScheduler<F128>| {
            let [mut bytecode, mut ram] = tail.products.each_ref().map(Case::core);
            let mut sheets = tail.reduction_core();
            let cores: &mut [&mut dyn ProveRounds<F128>] =
                &mut [&mut bytecode, &mut ram, &mut sheets];
            let challenges = batch.check_with(cores, &mut [], scheduler).challenges;
            let rows = tail.trace.source().rows();
            let columns = column_pass(rows, &challenges).unwrap();
            assert_eq!(columns, column_values(rows, &challenges));
            if let Some(bits) = &bits {
                let opening = [&rho[..], &challenges].concat();
                let terms = columns.iter().enumerate();
                assert_eq!(
                    terms
                        .map(|(y, &column)| equality(&rho, y) * column)
                        .sum::<F128>(),
                    mle_at(bits, &opening).unwrap()
                );
            }
            for (member, core) in [bytecode, ram].iter().enumerate() {
                let product = &tail.products[member];
                let (weight, chunks) = core.final_values().unwrap();
                assert_eq!(weight, product.relation.leaf_values(&challenges)[0]);
                for (chunk, point) in product.points.iter().enumerate() {
                    let start = SyntheticTrace::indicator_start(5 * member + chunk).unwrap();
                    let zero = equality(point, 0);
                    let indicators = (1..16)
                        .map(|digit| (equality(point, digit) + zero) * columns[start + digit - 1]);
                    assert_eq!(chunks[chunk], zero + indicators.sum::<F128>());
                }
            }
            for (weight, &value) in tail.weights.iter().zip(sheets.final_values().unwrap()) {
                let terms = weight.iter().zip(&columns).map(|(&w, &column)| w * column);
                assert_eq!(value, terms.sum::<F128>());
            }
        };
        for threads in POOLS {
            on_pool(threads, || {
                check(&mut SequentialRounds);
                check(&mut ReverseRounds);
            });
        }
    }
}

// keep: (c) a leg with coefficient zero, and one whose equality vanishes after the first bind
#[test]
fn vanishing_legs_match_the_definition() {
    let mut tail = Tail::new(8);
    tail.legs[1].coefficient = ZERO;
    let mut challenges = point(8, &mut rng(0x7a11_2e20));
    challenges[0] = ONE + tail.legs[0].point[0];
    let run = tail.reduction().run(&challenges);
    for threads in POOLS {
        on_pool(threads, || {
            let mut core = tail.reduction_core();
            run.check(&mut core);
            assert_eq!(core.final_values().unwrap(), &run.leaf_values[..3]);
        });
    }
}

/// Runs `pass`, whose output alone, of `output_bytes`, may outlive it, and drops the output.
fn measure<T: Send>(
    pool: &ThreadPool,
    name: &str,
    pass: impl FnOnce() -> T + Send,
    output_bytes: impl FnOnce(&T) -> usize,
) -> AllocationStats {
    let threads = pool.current_num_threads();
    let allowance = threads * RAYON_WORKER_ALLOWANCE.bytes;
    let baseline = CountingAllocator::live_bytes();
    let measurement = AllocationMeasurement::begin();
    let output = pool.install(pass);
    let stats = measurement.finish();
    assert!(
        stats.allocs <= 256 + threads * RAYON_WORKER_ALLOWANCE.allocs,
        "{name}: {} allocations",
        stats.allocs
    );
    let bytes = output_bytes(&output);
    assert!(
        (bytes..=bytes + allowance).contains(&stats.final_bytes),
        "{name}: {} bytes retained for {bytes} output bytes",
        stats.final_bytes
    );
    drop(output);
    let live = CountingAllocator::live_bytes();
    assert!(
        (baseline..=baseline + allowance).contains(&live),
        "{name}: {live} live bytes after release, baseline {baseline}"
    );
    stats
}

/// The allocation counts of the sheet pass, both weight tables and the column pass.
fn measure_passes(pool: &ThreadPool, tail: &Tail) -> [usize; 4] {
    let table_bytes = |table: &Vec<F128>| table.capacity() * size_of::<F128>();
    let cycles = tail.sheets[0].len();
    let log_t = cycles.ilog2() as usize;
    let map = SyntheticTrace::column_map();
    let sheets = measure(
        pool,
        "g_pass_digits",
        || g_pass_digits(&tail.trace, &map, &tail.weights).unwrap(),
        |tables| {
            tables.capacity() * size_of::<Vec<F128>>()
                + tables.iter().map(table_bytes).sum::<usize>()
        },
    );
    let [five, two] = tail.products.each_ref().map(|product| {
        let pass = || combined_weight(log_t, &product.terms).unwrap();
        measure(pool, "combined_weight", pass, table_bytes)
    });
    let challenges = vec![F128::from_raw(79); log_t];
    let columns = measure(
        pool,
        "column_pass",
        || column_pass(tail.trace.source().rows(), &challenges).unwrap(),
        |_| 0,
    );
    let threads = pool.current_num_threads();
    let field_elements = SHEET_COLUMNS + threads * 8192 + cycles;
    assert!(
        columns.peak_bytes
            <= field_elements * size_of::<F128>() + threads * RAYON_WORKER_ALLOWANCE.bytes,
        "column_pass: {} peak bytes",
        columns.peak_bytes
    );
    [sheets, five, two, columns].map(|stats| stats.allocs)
}

fn check_memory(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    let sizes = if threads == 1 {
        &[8, 14, 17][..]
    } else {
        &[14, 17]
    };
    let tails: Vec<_> = sizes
        .iter()
        .map(|&log_t| {
            let tail = pool.install(|| Tail::new(log_t));
            let _ = measure_passes(pool, &tail);
            (log_t, tail)
        })
        .collect();
    for (log_t, tail) in tails {
        pool.install(|| {
            let baseline = CountingAllocator::live_bytes();
            let [mut bytecode, mut ram] = tail.products.each_ref().map(Case::core);
            let mut sheets = tail.reduction_core();
            let claims = [
                tail.products[0].relation.claim(),
                tail.products[1].relation.claim(),
                tail.reduction().claim(),
            ];
            let cores: [&mut dyn ProveRounds<F128>; 3] = [&mut bytecode, &mut ram, &mut sheets];
            let r = F128::from_raw(79);
            for (core, mut claim) in cores.into_iter().zip(claims) {
                let measurement = AllocationMeasurement::begin();
                for round in 0..log_t {
                    let bind = (round > 0).then_some(r);
                    claim = core.prove_round(bind, round, claim).unwrap().evaluate(r);
                }
                core.finish_rounds(r).unwrap();
                let allocs = measurement.finish().allocs;
                assert!(
                    allocs <= 16 * log_t + 64 + threads * RAYON_WORKER_ALLOWANCE.allocs,
                    "{allocs} allocations over {log_t} rounds"
                );
            }
            drop((bytecode, ram, sheets));
            drain_drops(pool);
            let live = CountingAllocator::live_bytes();
            assert!(
                live <= baseline + threads * RAYON_WORKER_ALLOWANCE.bytes,
                "{live} live bytes after {log_t} rounds, baseline {baseline}"
            );
        });
    }
}

// keep: (a) passes and rounds allocate a bounded number of times and release their storage
allocation_tests! {
    memory => check_memory;
}

// keep: (a) pass allocation counts do not grow from 4 to 64 cycle chunks, whichever runs first
#[test]
fn pass_allocations_do_not_grow_with_chunks() {
    with_allocation_pool(1, |pool| {
        let tails = [14, 18].map(|log_t| pool.install(|| Tail::new(log_t)));
        for sample in 0..8 {
            let mut counts = [[0; 4]; 2];
            for index in [sample % 2, 1 - sample % 2] {
                counts[index] = measure_passes(pool, &tails[index]);
            }
            let [small, large] = counts;
            for (small, large) in small.into_iter().zip(large) {
                assert!(large <= small + RAYON_WORKER_ALLOWANCE.allocs, "{counts:?}");
            }
        }
    });
}
