use crate::support::allocator::{AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE};
use crate::support::shape::{selector, source_word, table_index};
use crate::support::trace::TableTrace;
use crate::support::{allocation_tests, equality, on_pool, point, rng, ONE, POOLS, ZERO};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::router::fold::{fold_pass, FoldLayout, FoldOutput};
use binary_jolt_kernels::router::shape::{
    selector_counts, synthetic_router_shapes, BitEntry, RouteEntry, RouterError, RouterShape,
    RouterShapeRequest, SelectorFactor, WordSource,
};
use binary_jolt_kernels::source::{CycleSource, RowDigitError, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::F128;
use rand_chacha::rand_core::RngCore;
use rayon::ThreadPool;
use std::mem::size_of;
use std::sync::Arc;

type Trace = Arc<ValidatedTrace<TableTrace>>;

/// The source word whose only bit is the constant one.
fn one() -> WordSource {
    WordSource::Bits(vec![BitEntry::One])
}

fn indicator(column: usize, value: usize) -> BitEntry {
    BitEntry::Indicator { column, value }
}

fn digit_bit(column: usize, bit: usize) -> BitEntry {
    BitEntry::DigitBit { column, bit }
}

/// A shape over `(column, width)` factors, whose word slots follow the six bit
/// slots and whose factor slots follow those.
fn shape(sources: Vec<WordSource>, factors: &[(usize, usize)]) -> RouterShape {
    let mut slots = 6 + sources.len().ilog2() as usize;
    let word_slots = (6..slots).collect();
    let factors = factors
        .iter()
        .map(|&(column, width)| {
            slots += width;
            SelectorFactor {
                column,
                slots: (slots - width..slots).collect(),
            }
        })
        .collect();
    RouterShape::new(RouterShapeRequest {
        slots,
        sources,
        factors,
        word_slots,
        log_outputs: 0,
        route: vec![],
    })
    .unwrap()
}

/// The same shape with a random routing support, which the fold never reads.
fn routed(shape: &RouterShape, seed: u64) -> RouterShape {
    let mut rng = rng(seed);
    let mut below = |bound: usize| rng.next_u32() as usize % bound;
    let route = (0..16)
        .map(|_| RouteEntry {
            column: below(1 << shape.log_outputs()),
            source: below(shape.sources().len() * 64),
            selector: below(shape.selectors()),
        })
        .collect();
    RouterShape::new(RouterShapeRequest {
        slots: shape.slots(),
        sources: shape.sources().to_vec(),
        factors: shape.factors().to_vec(),
        word_slots: shape.word_slots().to_vec(),
        log_outputs: shape.log_outputs(),
        route,
    })
    .unwrap()
}

/// All-rows synthetic tables with absent RAM and position digits, and all-ones
/// words at the first cycle of each selector value.
fn synthetic(log_t: usize, seed: u64) -> TableTrace {
    let rows = 1 << (log_t - 2);
    let source = SyntheticTrace::new(SynthProfile::AllRows, log_t, rows, seed).unwrap();
    let mut trace = TableTrace::copy_of(&source);
    for column in 5..12 {
        for cycle in (0..trace.cycles).filter(|cycle| (cycle + column).is_multiple_of(7)) {
            trace.columns[column].digits[cycle] = None;
        }
    }
    for shape in synthetic_router_shapes().unwrap() {
        let mut seen = vec![false; shape.selectors()];
        for cycle in 0..trace.cycles {
            let Some(selector) = selector(&trace, &shape, cycle) else {
                continue;
            };
            if !std::mem::replace(&mut seen[selector], true) {
                let row = trace.indices[cycle];
                trace.words.iter_mut().for_each(|w| w[cycle] = u64::MAX);
                trace.bytecode.iter_mut().for_each(|w| w[row] = u64::MAX);
            }
        }
    }
    trace
}

/// `sum_j eq(point, j) Source[s, j] Select[h, j]`, one cycle and one bit at a time.
fn definition(
    source: &TableTrace,
    shapes: &[RouterShape],
    point: &[F128],
    columns: &[usize],
) -> FoldOutput {
    let table = |len: usize| vec![ZERO; len];
    let mut output = FoldOutput {
        folds: shapes.iter().map(|shape| table(shape.fold_len())).collect(),
        ra_fold: table(source.bytecode_rows()),
        histograms: columns
            .iter()
            .map(|&c| table(1 << source.bits(c)))
            .collect(),
    };
    for cycle in 0..source.cycles() {
        let weight = equality(point, cycle);
        output.ra_fold[source.bytecode_index(cycle)] += weight;
        for (&column, histogram) in columns.iter().zip(&mut output.histograms) {
            if let Some(digit) = source.digit(column, cycle) {
                histogram[digit] += weight;
            }
        }
        for (shape, fold) in shapes.iter().zip(&mut output.folds) {
            let Some(selector) = selector(source, shape, cycle) else {
                continue;
            };
            for (word_index, word) in shape.sources().iter().enumerate() {
                let word = source_word(source, word, cycle);
                for bit in (0..64).filter(|bit| word >> bit & 1 != 0) {
                    fold[table_index(shape, 64 * word_index + bit, selector)] += weight;
                }
            }
        }
    }
    output
}

/// Byte-bucket choices: no selector, every third, the first eight, every
/// selector of the odd shapes only, and all.
fn byte_layouts(shapes: &[RouterShape]) -> Vec<Vec<Vec<usize>>> {
    let choices: [fn(usize, usize) -> bool; 5] = [
        |_, _| false,
        |_, selector| selector % 3 == 0,
        |_, selector| selector < 8,
        |shape, _| shape % 2 == 1,
        |_, _| true,
    ];
    let values = |byte: fn(usize, usize) -> bool| {
        let shapes = shapes.iter().enumerate();
        shapes
            .map(|(index, shape)| (0..shape.selectors()).filter(|&h| byte(index, h)).collect())
            .collect()
    };
    choices.into_iter().map(values).collect()
}

/// Every pool, routing support and byte layout gives the defining sums at each point.
fn check(source: TableTrace, shapes: &[RouterShape], points: &[Vec<F128>], columns: &[usize]) {
    let trace = Arc::new(source.validated());
    let source = trace.source().as_ref();
    let counts: Vec<_> = shapes
        .iter()
        .map(|shape| {
            let mut counts = vec![0; shape.selectors()];
            for selector in (0..source.cycles()).filter_map(|cycle| selector(source, shape, cycle))
            {
                counts[selector] += 1;
            }
            counts
        })
        .collect();
    let expected: Vec<_> = points
        .iter()
        .map(|point| definition(source, shapes, point, columns))
        .collect();
    let routed: Vec<_> = (0..).zip(shapes).map(|(i, s)| routed(s, 818 + i)).collect();
    for threads in POOLS {
        on_pool(threads, || {
            let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
            for (shape, counts) in shapes.iter().zip(&counts) {
                assert_eq!(&selector_counts(&trace, shape).unwrap(), counts);
            }
            for shapes in [shapes, &routed] {
                for values in byte_layouts(shapes) {
                    let layout = FoldLayout::new(&trace, shapes, &values).unwrap();
                    for (point, expected) in points.iter().zip(&expected) {
                        let actual =
                            fold_pass(&trace, shapes, point, &plan, &layout, columns).unwrap();
                        assert_eq!(actual.folds, expected.folds);
                        assert_eq!(actual.ra_fold, expected.ra_fold);
                        assert_eq!(actual.histograms, expected.histograms);
                    }
                }
            }
        });
    }
}

// keep: (c) the protocol shapes on a compact layout (log_T <= 12) and on two cycle chunks
#[test]
fn synthetic_shapes_match_definition() {
    let mut rng = rng(818);
    for log_t in (3..=8).chain([13]) {
        let source = synthetic(log_t, log_t as u64 + 821);
        let mut shapes = synthetic_router_shapes().unwrap();
        shapes.push(shape(
            vec![WordSource::Bits(vec![
                indicator(5, 0),
                digit_bit(5, 3),
                BitEntry::One,
                BitEntry::Zero,
                indicator(18, 0),
            ])],
            &[(10, 3)],
        ));
        let points = [
            point(log_t, &mut rng),
            (0..log_t)
                .map(|_| F128::from_raw(u128::from(rng.next_u32() & 1)))
                .collect(),
        ];
        let columns: Vec<_> = (0..source.columns.len()).collect();
        check(source, &shapes, &points, &columns);
    }
}

// keep: (c) bytecode words fold over more than one 4096-row chunk
#[test]
fn row_chunks_match_definition() {
    let source = synthetic(15, 833);
    assert!(source.bytecode_rows > 4096);
    let shapes = [shape(vec![WordSource::Bytecode(0), one()], &[(12, 6)])];
    check(source, &shapes, &[point(15, &mut rng(834))], &[12, 18]);
}

// keep: (c) zero-width factors, row-only words, absent flags and flag marginals at degenerate points
#[test]
fn flag_banks_match_definition() {
    let mut rng = rng(837);
    let points = [
        point(3, &mut rng),
        vec![ZERO; 3],
        vec![ONE, ZERO, ZERO],
        vec![ONE, ZERO, ONE],
    ];
    let bytecode = || WordSource::Bytecode(0);
    // Column 0 is absent at cycles 1, 4 and 6, column 1 is a present row flag
    // and column 2 is absent at even cycles.
    for (shapes, columns) in [
        (vec![shape(vec![one()], &[(0, 0)])], vec![0]),
        (
            vec![shape(
                vec![WordSource::Bits(vec![indicator(0, 0), BitEntry::One])],
                &[(0, 0)],
            )],
            vec![0],
        ),
        (
            vec![shape(
                vec![
                    bytecode(),
                    WordSource::Bits(vec![BitEntry::One, indicator(2, 0)]),
                ],
                &[(1, 0)],
            )],
            vec![1, 2],
        ),
        // Word storage after a one-entry constant bank starts unaligned.
        (
            vec![
                shape(vec![one()], &[(0, 0)]),
                shape(vec![WordSource::Trace(0)], &[(0, 0)]),
                shape(vec![bytecode()], &[(1, 0)]),
                shape(vec![WordSource::Trace(0), bytecode()], &[(0, 0), (1, 0)]),
            ],
            vec![0, 1],
        ),
    ] {
        let source = TableTrace::new(8)
            .with_word(|_| rng.next_u64())
            .with_bytecode_word(|_| 0x8123_4567_89ab_cdef)
            .with_column(0, |j| (![1, 4, 6].contains(&j)).then_some(0))
            .with_row_column(0, |_| Some(0))
            .with_column(0, |j| (j % 2 == 1).then_some(0));
        check(source, &shapes, &points, &columns);
    }
}

// keep: (c) digits wider than one nibble position
#[test]
fn wide_digit_matches_definition() {
    let source = TableTrace::new(32)
        .with_column(0, |_| Some(0))
        .with_column(5, |j| (j != 7).then_some(j));
    let word = WordSource::Bits(vec![indicator(1, 31), digit_bit(1, 4), BitEntry::One]);
    let shapes = [shape(vec![word], &[(0, 0)])];
    check(source, &shapes, &[point(5, &mut rng(835))], &[1]);
}

// keep: (c) selectors no cycle observes keep zero folds and histograms, compact or not
#[test]
fn sparse_selectors_match_definition() {
    let shapes = [
        shape(
            vec![
                WordSource::Trace(0),
                WordSource::Bits(vec![
                    indicator(0, 3),
                    digit_bit(0, 1),
                    indicator(2, 0),
                    BitEntry::One,
                ]),
                WordSource::Bytecode(0),
                WordSource::Zero,
            ],
            &[(0, 2)],
        ),
        shape(vec![WordSource::Bytecode(0), WordSource::Zero], &[(1, 2)]),
        shape(vec![one(), WordSource::Zero], &[(3, 2)]),
    ];
    for cycles in [4_usize, 1024, 8192] {
        let source = TableTrace::new(cycles)
            .with_word(|j| 1 << (j % 4))
            .with_rows(4, |j| j % 4)
            .with_bytecode_word(|row| 1 << (row + 8))
            .with_column(2, |j| [Some(3), None, Some(2), None][j % 4])
            .with_row_column(2, |_| Some(3))
            .with_column(0, |j| (j % 2 == 0).then_some(0))
            .with_column(2, |_| None);
        let log_t = cycles.ilog2();
        let points = [
            vec![ZERO; log_t as usize],
            (0..log_t)
                .map(|bit| F128::from_raw(0x1234 + u128::from(bit)))
                .collect(),
        ];
        check(source, &shapes, &points, &[0, 1, 2, 3]);
    }
}

// keep: (c) 2^18 cycles read digits in bulk tiles
#[test]
fn bulk_digits_match_definition() {
    let source = TableTrace::new(1 << 18)
        .with_word(|j| {
            (j as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left((j % 64) as u32)
        })
        .with_rows(4, |j| j % 4)
        .with_column(0, |j| (j % 3 != 0).then_some(0));
    let flags = WordSource::Bits(vec![BitEntry::One, indicator(0, 0)]);
    let shapes = [shape(vec![WordSource::Trace(0), flags], &[(0, 0)])];
    let point = (0..18).map(|bit| F128::from_raw(bit + 2)).collect();
    check(source, &shapes, &[point], &[0]);
}

// keep: (c) a source without digit columns still folds its bytecode addresses, leaving row 1 unvisited
#[test]
fn address_fold_needs_no_digit_columns() {
    for log_t in [2, 18] {
        let source = TableTrace::new(1 << log_t).with_rows(4, |j| [2, 0, 2, 3][j % 4]);
        let point = (0..log_t).map(|bit| F128::from_raw(bit + 2)).collect();
        check(source, &[], &[point], &[]);
    }
}

// keep: (c) hand-computed folds: one set bit at vertex zero, and the constant bank at any point
#[test]
fn literal_folds() {
    let mut rng = rng(826);
    for (word, point, bit) in [
        (WordSource::Trace(0), vec![ZERO; 3], 1),
        (one(), point(3, &mut rng), 0),
        (one(), vec![ONE, ZERO, ONE], 0),
    ] {
        let source = TableTrace::new(8)
            .with_word(|j| if j == 0 { 2 } else { rng.next_u64() })
            .with_column(0, |_| Some(0));
        let trace = Arc::new(source.validated());
        let shapes = [shape(vec![word], &[(0, 0)])];
        let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
        let mut literal = vec![ZERO; 64];
        literal[bit] = ONE;
        for values in [vec![], vec![0]] {
            let layout = FoldLayout::new(&trace, &shapes, &[values]).unwrap();
            let result = fold_pass(&trace, &shapes, &point, &plan, &layout, &[0]).unwrap();
            assert_eq!(result.folds, [literal.as_slice()]);
            assert_eq!(result.ra_fold, [ONE]);
            assert_eq!(result.histograms, [[ONE]]);
        }
    }
}

// keep: (a) the layout is a deterministic function of the counts: ties take the lower value, zero counts none
#[test]
fn byte_bucket_values_order() {
    for (counts, limit, values) in [
        (&[2, 7, 5, 7, 1, 7][..], 2, &[1, 3][..]),
        (&[0, 7, 0, 7, 1], 8, &[1, 3, 4]),
        (&[0; 4], 8, &[]),
    ] {
        assert_eq!(FoldLayout::byte_bucket_values(counts, limit), values);
    }
}

fn output_bytes(output: &FoldOutput) -> usize {
    let tables = || output.folds.iter().chain(&output.histograms);
    (output.folds.capacity() + output.histograms.capacity()) * size_of::<Vec<F128>>()
        + (output.ra_fold.capacity() + tables().map(Vec::capacity).sum::<usize>())
            * size_of::<F128>()
}

/// Returns the allocation count of one warm fold after checking its byte bounds.
fn measured_allocations(log_t: usize, threads: usize) -> usize {
    let runtime_bytes = RAYON_WORKER_ALLOWANCE.bytes * threads;
    let trace = Arc::new(synthetic(log_t, 830).validated());
    let shapes = synthetic_router_shapes().unwrap();
    let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
    let layout = FoldLayout::new(&trace, &shapes, &vec![vec![]; shapes.len()]).unwrap();
    let point = vec![F128::from_raw(7); log_t];
    let columns: Vec<_> = (0..trace.source().digit_columns()).collect();
    let fold = || fold_pass(&trace, &shapes, &point, &plan, &layout, &columns).unwrap();
    drop(fold());
    let baseline = CountingAllocator::live_bytes();
    let measurement = AllocationMeasurement::begin();
    let result = fold();
    let stats = measurement.finish();
    let returned = output_bytes(&result);
    assert!(
        (returned..=returned + runtime_bytes).contains(&stats.final_bytes),
        "log_t={log_t}, threads={threads}: live {} for {returned} returned",
        stats.final_bytes,
    );
    assert!((baseline + returned..=baseline + returned + runtime_bytes)
        .contains(&CountingAllocator::live_bytes()));
    let histograms: usize = columns.iter().map(|&c| 1 << trace.source().bits(c)).sum();
    let buckets = (layout.entries() + histograms) * threads * size_of::<F128>();
    let scatter = trace.source().cycles() * size_of::<F128>();
    let peak = returned + buckets + scatter + runtime_bytes;
    assert!(
        stats.peak_bytes <= peak,
        "peak {} exceeds {peak}",
        stats.peak_bytes
    );
    drop(result);
    assert!((baseline..=baseline + runtime_bytes).contains(&CountingAllocator::live_bytes()));
    stats.allocs
}

fn meets_budget(pool: &ThreadPool) {
    let threads = pool.current_num_threads();
    if threads > 1 {
        let _ = pool.install(|| measured_allocations(17, threads));
        return;
    }
    let [smallest, first, later] =
        [8, 14, 17].map(|log_t| pool.install(|| measured_allocations(log_t, threads)));
    for allocs in [smallest, first, later] {
        assert!(
            allocs <= 256 + RAYON_WORKER_ALLOWANCE.allocs,
            "{allocs} allocations"
        );
    }
    assert!(later <= first + RAYON_WORKER_ALLOWANCE.allocs);
}

// keep: (a) allocation count, peak and retained bytes of one fold, independent of the cycle count
allocation_tests! {
    allocations => meets_budget;
}

// keep: (e) malformed banks, slots, factors, routes and dimensions name the offending value
#[test]
fn shape_rejects_malformed_requests() {
    let factor = || SelectorFactor {
        column: 0,
        slots: vec![],
    };
    let base = || RouterShapeRequest {
        slots: 6,
        sources: vec![WordSource::Zero],
        factors: vec![factor()],
        word_slots: vec![],
        log_outputs: 0,
        route: vec![],
    };
    let bank = |slots, words, word_slots| RouterShapeRequest {
        slots,
        sources: vec![WordSource::Zero; words],
        word_slots,
        ..base()
    };
    let factors = |count| RouterShapeRequest {
        factors: vec![factor(); count],
        ..base()
    };
    let route = |(column, source, selector)| RouterShapeRequest {
        route: vec![RouteEntry {
            column,
            source,
            selector,
        }],
        ..base()
    };
    let route_error = |triple, axis, bound| RouterError::Route {
        triple,
        axis,
        bound,
    };
    let entries = RouterShapeRequest {
        sources: vec![WordSource::Bits(vec![BitEntry::Zero; 65])],
        ..base()
    };
    let variables = usize::BITS as usize - 5;
    let outputs = RouterShapeRequest {
        log_outputs: variables,
        ..base()
    };
    for (request, error) in [
        (
            bank(8, 3, vec![6]),
            RouterError::SourceListLength { len: 3 },
        ),
        (
            entries,
            RouterError::BitsEntries {
                slot: 0,
                entries: 65,
            },
        ),
        (factors(0), RouterError::Factors { count: 0 }),
        (factors(4), RouterError::Factors { count: 4 }),
        (
            bank(8, 4, vec![6]),
            RouterError::WordVariables {
                expected: 2,
                actual: 1,
            },
        ),
        (bank(7, 2, vec![5]), RouterError::SlotRepeated { slot: 5 }),
        (
            bank(7, 2, vec![7]),
            RouterError::SlotRange { slot: 7, slots: 7 },
        ),
        (route((1, 0, 0)), route_error((1, 0, 0), "output", 1)),
        (route((0, 64, 0)), route_error((0, 64, 0), "source", 64)),
        (route((0, 0, 1)), route_error((0, 0, 1), "selector", 1)),
        (
            bank(variables, 1, vec![]),
            RouterError::Dimension { variables },
        ),
        (outputs, RouterError::Dimension { variables }),
    ] {
        assert_eq!(RouterShape::new(request), Err(error));
    }
}

// keep: (e) references outside the source name the bank, column, width or entry
#[test]
fn source_references_are_checked() {
    let trace = TableTrace::new(8)
        .with_word(|_| 0)
        .with_bytecode_word(|_| 0)
        .with_column(0, |_| Some(0))
        .with_column(4, |_| Some(0))
        .validated();
    let word = |word| shape(vec![word], &[(0, 0)]);
    let bits = |entry| word(WordSource::Bits(vec![entry]));
    let word_error = |bank| RouterError::WordIndex {
        bank,
        index: 1,
        words: 1,
    };
    let column_error = RouterError::Column {
        column: 2,
        columns: 2,
    };
    let entry_error = |kind, value| RouterError::Entry {
        column: 1,
        kind,
        value,
        bound: value,
    };
    for (shape, error) in [
        (word(WordSource::Trace(1)), word_error("trace")),
        (word(WordSource::Bytecode(1)), word_error("bytecode")),
        (bits(indicator(2, 0)), column_error.clone()),
        (bits(digit_bit(2, 0)), column_error.clone()),
        (bits(indicator(1, 16)), entry_error("indicator", 16)),
        (bits(digit_bit(1, 4)), entry_error("digit bit", 4)),
        (shape(vec![WordSource::Zero], &[(2, 0)]), column_error),
        (
            shape(vec![WordSource::Zero], &[(1, 3)]),
            RouterError::FactorWidth {
                column: 1,
                expected: 4,
                actual: 3,
            },
        ),
    ] {
        assert_eq!(selector_counts(&trace, &shape), Err(error));
    }
}

// keep: (e) a layout, plan, point or histogram column of another geometry is refused
#[test]
fn fold_rejects_mismatched_inputs() {
    let setup = |cycles, rows| -> (Trace, ScatterPlan<TableTrace>) {
        let source = TableTrace::new(cycles)
            .with_rows(rows, |_| 0)
            .with_word(|_| 0)
            .with_column(0, |_| Some(0));
        let trace = Arc::new(source.validated());
        let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
        (trace, plan)
    };
    let table_error = |table, expected, actual| RouterError::TableLength {
        table,
        expected,
        actual,
    };
    let (trace, plan) = setup(8, 1);
    let (_, fewer_cycles) = setup(4, 1);
    let (_, more_rows) = setup(8, 2);
    let shapes = [shape(vec![WordSource::Trace(0)], &[(0, 0)])];
    let constant = [shape(vec![one()], &[(0, 0)])];
    for (values, error) in [
        (vec![], table_error("layout shapes", 1, 0)),
        (
            vec![vec![0, 0]],
            RouterError::Layout {
                shape: 0,
                selector: 0,
                bound: 1,
            },
        ),
        (
            vec![vec![1]],
            RouterError::Layout {
                shape: 0,
                selector: 1,
                bound: 1,
            },
        ),
    ] {
        assert_eq!(
            FoldLayout::new(&trace, &shapes, &values).unwrap_err(),
            error
        );
    }
    let layout = FoldLayout::new(&trace, &shapes, &[vec![]]).unwrap();
    let empty = FoldLayout::new(&trace, &[], &[]).unwrap();
    let other = FoldLayout::new(&trace, &constant, &[vec![]]).unwrap();
    for (log_t, plan, layout, columns, error) in [
        (
            4,
            &plan,
            &layout,
            &[][..],
            RouterError::PointLength {
                expected: 3,
                actual: 4,
            },
        ),
        (
            3,
            &plan,
            &layout,
            &[1],
            RouterError::Column {
                column: 1,
                columns: 1,
            },
        ),
        (3, &plan, &empty, &[], table_error("layout shapes", 1, 0)),
        (
            3,
            &plan,
            &other,
            &[],
            table_error("layout geometry", layout.entries(), other.entries()),
        ),
        (
            3,
            &fewer_cycles,
            &layout,
            &[],
            table_error("scatter cycles", 8, 4),
        ),
        (
            3,
            &more_rows,
            &layout,
            &[],
            table_error("scatter rows", 1, 2),
        ),
    ] {
        let point = vec![ZERO; log_t];
        assert_eq!(
            fold_pass(&trace, &shapes, &point, plan, layout, columns).unwrap_err(),
            error
        );
    }
}

// keep: (e) row digits widened after validation report the earliest row, then the factor before the histogram
#[test]
fn late_row_digit_is_rejected() {
    // Rows 0 and 8191 lie in different row chunks.
    for (faults, (column, row)) in [
        ([(12, 8191), (13, 0)], (13, 0)),
        ([(13, 0), (12, 0)], (12, 0)),
    ] {
        let mut source = synthetic(15, 835);
        source.late_rows = faults
            .map(|(column, row)| (column, row, 1 << source.bits(column)))
            .to_vec();
        let bound = 1 << source.bits(column);
        let trace = Arc::new(source.validated());
        let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
        let shapes = [shape(vec![WordSource::Bytecode(0), one()], &[(12, 6)])];
        let layout = FoldLayout::new(&trace, &shapes, &[vec![]]).unwrap();
        let point = point(15, &mut rng(836));
        trace.source().arm();
        for threads in POOLS {
            let result = on_pool(threads, || {
                fold_pass(&trace, &shapes, &point, &plan, &layout, &[13])
            });
            assert_eq!(
                result.unwrap_err(),
                RouterError::RowDigit(RowDigitError {
                    column,
                    row,
                    digit: bound,
                    bound,
                })
            );
        }
    }
}
