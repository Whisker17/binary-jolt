use crate::support::allocator::{
    AllocationMeasurement, AllocationStats, CountingAllocator, RAYON_WORKER_ALLOWANCE,
};
use crate::support::trace::{optional_group, present_group, Column, TableTrace};
use crate::support::{
    allocation_tests, equality, on_pool, point, rng, weighted_bits, ONE, POOLS, ZERO,
};
use binary_jolt_arith::{BitLinearMap, Configuration};
use binary_jolt_kernels::memory::{
    address_column, fold_words, inc_lift, row_weights, MemoryError, MemoryTrace, RowWeight,
    MAX_ADDRESS_BITS,
};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::source::{CycleSource, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticMemory, SyntheticTrace};
use jolt_field::F128;
use rand_chacha::rand_core::RngCore;
use rayon::ThreadPool;
use std::mem::size_of;
use std::sync::Arc;

const ADDRESSES: [usize; 8] = [0x54321, 0x54321, 0, 0, 0x102, 0, 0x102, 0x102];
/// The word and columns `SyntheticMemory` reads, numbered as in `SyntheticTrace`.
const INC_WORD: usize = 5;
const STORE: usize = 17;
const REGISTERS: [usize; 3] = [21, 22, 23];
const RAM: usize = 24;

fn address(widths: &[usize], cycle: usize) -> usize {
    ADDRESSES[cycle % 8] & ((1 << widths.iter().sum::<usize>()) - 1)
}

/// Repeated and shared addresses split into chunks of `widths` bits, and
/// nonzero increments.
fn trace(log_t: usize, widths: &[usize]) -> TableTrace {
    let mut random = rng(739);
    let rows = if log_t >= 6 { 64 } else { 8 };
    let mut trace = TableTrace::new(1 << log_t).with_rows(rows, |cycle| cycle % rows);
    let cycles = 0..trace.cycles;
    trace.words = vec![Vec::new(); INC_WORD + 1];
    trace.words[INC_WORD] = cycles.clone().map(|_| random.next_u64() | 1).collect();
    trace.columns = vec![Column::default(); 29];
    trace.set_rows(STORE, |row| matches!(row % 8, 2 | 4 | 6).then_some(0));
    for (operand, column) in REGISTERS.into_iter().enumerate() {
        trace.columns[column].bits = 5;
        trace.set_rows(column, |row| Some((row + operand) % 32));
    }
    let mut shift = 0;
    for (column, &bits) in trace.columns[RAM..].iter_mut().zip(widths) {
        column.bits = bits;
        column.digits = cycles
            .clone()
            .map(|cycle| Some((address(widths, cycle) >> shift) & ((1 << bits) - 1)))
            .collect();
        shift += bits;
    }
    trace
}

fn memory(trace: &Arc<TableTrace>, chunks: usize) -> MemoryTrace {
    MemoryTrace::new(
        Configuration::RV64I,
        present_group(trace, (RAM..RAM + chunks).collect()),
        present_group(trace, REGISTERS.to_vec()),
        optional_group(trace, vec![STORE]),
    )
    .unwrap()
}

fn validated(trace: &Arc<TableTrace>) -> Arc<ValidatedTrace<TableTrace>> {
    Arc::new(ValidatedTrace::new(Arc::clone(trace)).unwrap())
}

fn random_lift(seed: u64) -> (Vec<F128>, BitLinearMap<F128>) {
    let weights = point(64, &mut rng(seed));
    let lift = BitLinearMap::new(weights.as_slice().try_into().unwrap());
    (weights, lift)
}

fn check_cycle_views(log_t: usize, widths: &[usize]) {
    let trace = Arc::new(trace(log_t, widths));
    let memory = memory(&trace, widths.len());
    assert_eq!(memory.cycles(), 1 << log_t);
    assert_eq!(memory.address_bits(), widths.iter().sum::<usize>());

    let mut random = rng(91);
    let (weights, lift) = random_lift(90);
    let expected: Vec<_> = trace.words[INC_WORD]
        .iter()
        .map(|&word| weighted_bits(&weights, word))
        .collect();
    let checked = validated(&trace);
    assert_eq!(inc_lift(&checked, INC_WORD, &lift).unwrap(), expected);

    let address_point = point(memory.address_bits(), &mut random);
    let expected: Vec<_> = (0..trace.cycles)
        .map(|cycle| equality(&address_point, address(widths, cycle)))
        .collect();
    assert_eq!(address_column(&memory, &address_point).unwrap(), expected);

    let cycle_point = point(log_t, &mut random);
    let plan = ScatterPlan::new(checked).unwrap();
    for (weight, offset) in [
        (RowWeight::Eq(&cycle_point), 0),
        (RowWeight::Next(&cycle_point), -1),
        (RowWeight::Previous(&cycle_point, 1), 1),
        (RowWeight::Previous(&cycle_point, 2), 2),
    ] {
        let mut expected = vec![ZERO; trace.bytecode_rows];
        for (cycle, &row) in trace.indices.iter().enumerate() {
            let shifted = cycle.checked_add_signed(offset);
            if let Some(vertex) = shifted.filter(|&vertex| vertex < trace.cycles) {
                expected[row] += equality(&cycle_point, vertex);
            }
        }
        assert_eq!(row_weights(&plan, weight).unwrap(), expected, "{offset}");
    }

    let ram = present_group(&trace, (RAM..RAM + widths.len()).collect());
    let expected = ram.bytes().to_vec();
    let pointer = ram.bytes().as_ptr();
    let memory = MemoryTrace::new(
        Configuration::RV64I,
        ram,
        present_group(&trace, REGISTERS.to_vec()),
        optional_group(&trace, vec![STORE]),
    );
    let ram = MemoryTrace::into_ram_chunks(Arc::new(memory.unwrap())).unwrap();
    assert_eq!(ram.bytes(), expected);
    assert_eq!(ram.bytes().as_ptr(), pointer);
}

// keep: (c) lifted increments, addresses and row weights equal their defining sums
#[test]
fn cycle_views_match_definitions() {
    for threads in POOLS {
        on_pool(threads, || {
            for log_t in [3, 8] {
                for widths in [&[1][..], &[4, 4], &[8, 4], &[4; 5]] {
                    check_cycle_views(log_t, widths);
                }
            }
            // Two cycle chunks.
            check_cycle_views(13, &[2]);
        });
    }
}

// keep: (c) folded words equal their defining sums for every block size and across chunks
#[test]
fn word_folds_match_definitions() {
    let mut random = rng(92);
    let (weights, lift) = random_lift(93);
    let words: Vec<_> = (0..8192).map(|_| random.next_u64()).collect();
    let lifted: Vec<_> = words
        .iter()
        .map(|&word| weighted_bits(&weights, word))
        .collect();
    let full_point = point(13, &mut random);
    let blocks = (0..=12).map(|coordinates| (4096, coordinates));
    for (length, coordinates) in blocks.chain([(8192, 13)]) {
        let point = &full_point[..coordinates];
        let expected: Vec<F128> = lifted[..length]
            .chunks(1 << coordinates)
            .map(|block| {
                let terms = block.iter().enumerate();
                terms.map(|(low, &word)| equality(point, low) * word).sum()
            })
            .collect();
        for threads in POOLS {
            let folded = on_pool(threads, || fold_words(&words[..length], &lift, point));
            assert_eq!(folded.unwrap(), expected, "fold coordinates {coordinates}");
        }
    }
}

// keep: (c) final words replay the stores on the exposed, possibly narrower, address domain
#[test]
fn synthetic_memory_replays_stores() {
    let cases: [(&[usize], usize); 5] = [
        (&[1], 1),
        (&[4, 4], 8),
        (&[8, 4], 12),
        (&[4; 5], 20),
        (&[4; 5], 8),
    ];
    for (widths, address_bits) in cases {
        let source = trace(8, widths);
        let memory = SyntheticMemory::new(&source, address_bits, 93).unwrap();
        let word_count = 1 << address_bits;
        assert_eq!(memory.initial.len(), word_count);
        for (index, &(address, word)) in memory.initial.iter().enumerate() {
            assert_eq!(address, index as u64);
            assert_ne!(word, 0);
        }
        let mut expected: Vec<_> = memory.initial.iter().map(|&(_, word)| word).collect();
        for cycle in 0..source.cycles {
            if source.digit(STORE, cycle).is_some() {
                expected[address(widths, cycle) & (word_count - 1)] ^=
                    source.words[INC_WORD][cycle];
            }
        }
        assert_eq!(memory.final_words.as_slice(), expected);
        assert_eq!(memory.mask, 0..word_count.min(4096));
        assert_eq!(memory.io, expected[memory.mask.clone()]);
    }
}

// keep: (a) the synthetic memory columns hold the operands, keys and dependencies benchmarks assume
#[test]
fn synthetic_memory_columns_and_chained_dependencies_hold() {
    assert_eq!(
        SyntheticTrace::memory_columns(),
        ([24, 25, 26, 27, 28], REGISTERS, STORE)
    );
    assert_eq!(
        SyntheticTrace::packed_columns(),
        (18, [6, 7], [0, 1, 2, 3, 4, 24, 25, 26, 27, 28, 10, 11])
    );
    for profile in [
        SynthProfile::Local,
        SynthProfile::AllRows,
        SynthProfile::UniformDigits,
        SynthProfile::SmallValues,
        SynthProfile::Chained,
    ] {
        let trace = SyntheticTrace::new(profile, 13, 64, 94).unwrap();
        assert_eq!(trace.digit_columns(), 29);
        assert_eq!(trace.trace_words(), 8);
        for (operand, column) in REGISTERS.into_iter().enumerate() {
            assert!(trace.by_row(column));
            assert_eq!(trace.bits(column), 5);
            for row in 0..trace.bytecode_rows() {
                let register = (trace.bytecode_word(0, row) >> (5 * operand)) & 31;
                assert_eq!(trace.row_digit(column, row), Some(register as usize));
            }
        }
        for column in 24..29 {
            assert_eq!(trace.bits(column), 4);
        }
        for cycle in 0..trace.cycles() {
            let (first, second) = (trace.trace_word(0, cycle), trace.trace_word(1, cycle));
            let keys_differ = trace.digit(18, cycle).is_some();
            assert_eq!(
                [trace.trace_word(6, cycle), trace.trace_word(7, cycle)],
                if keys_differ { [0, second] } else { [first, 0] }
            );
            let accesses = trace.digit(14, cycle).is_some();
            for column in 24..29 {
                let expected = if accesses {
                    trace.digit(column - 19, cycle)
                } else {
                    Some(0)
                };
                assert_eq!(trace.digit(column, cycle), expected);
            }
            if profile != SynthProfile::Chained {
                continue;
            }
            if cycle != 0 {
                assert_eq!(trace.digit(21, cycle), trace.digit(23, cycle - 1));
            }
            for column in 5..10 {
                if cycle != 0 && trace.digit(STORE, cycle - 1).is_some() {
                    assert_eq!(trace.digit(column, cycle), trace.digit(column, cycle - 1));
                }
                let start = SyntheticTrace::indicator_start(column).unwrap();
                let digit = trace.digit(column, cycle).unwrap();
                for value in 1..16 {
                    let bit = start + value - 1;
                    assert_eq!(
                        (trace.rows()[cycle][bit / 64] >> (bit % 64)) & 1,
                        u64::from(digit == value)
                    );
                }
            }
        }
    }
}

// keep: (e) malformed group geometry returns its typed error
#[test]
fn malformed_groups_are_rejected() {
    /// Address widths, register columns, store columns, and a column's changed width.
    type Case<'a> = (
        &'a [usize],
        &'a [usize],
        &'a [usize],
        Option<(usize, usize)>,
        MemoryError,
    );
    assert_eq!(MAX_ADDRESS_BITS, 32);
    let store = &[STORE][..];
    let cases: [Case; 6] = [
        (
            &[],
            &REGISTERS,
            store,
            None,
            MemoryError::AddressBits { bits: 0 },
        ),
        (
            &[8, 8, 8, 8, 1],
            &REGISTERS,
            store,
            None,
            MemoryError::UnsupportedAddressBits {
                bits: 33,
                supported: 32,
            },
        ),
        (
            &[1],
            &[21, 22],
            store,
            None,
            MemoryError::RegisterColumns { columns: 2 },
        ),
        (
            &[1],
            &REGISTERS,
            store,
            Some((21, 4)),
            MemoryError::RegisterWidth {
                column: 21,
                bits: 4,
                expected: 5,
            },
        ),
        (
            &[1],
            &REGISTERS,
            &[STORE, STORE],
            None,
            MemoryError::StoreColumns { columns: 2 },
        ),
        (
            &[1],
            &REGISTERS,
            store,
            Some((STORE, 1)),
            MemoryError::StoreWidth {
                column: STORE,
                bits: 1,
            },
        ),
    ];
    for (widths, registers, store, width, expected) in cases {
        let mut trace = trace(3, widths);
        if let Some((column, bits)) = width {
            trace.columns[column].bits = bits;
        }
        let trace = Arc::new(trace);
        let result = MemoryTrace::new(
            Configuration::RV64I,
            present_group(&trace, (RAM..RAM + widths.len()).collect()),
            present_group(&trace, registers.to_vec()),
            optional_group(&trace, store.to_vec()),
        );
        assert_eq!(result.unwrap_err(), expected);
    }
    let [short, long] = [2, 3].map(|log_t| Arc::new(trace(log_t, &[1])));
    let result = MemoryTrace::new(
        Configuration::RV64I,
        present_group(&long, vec![RAM]),
        present_group(&short, REGISTERS.to_vec()),
        optional_group(&long, vec![STORE]),
    );
    assert_eq!(
        result.unwrap_err(),
        MemoryError::Cycles {
            group: "registers",
            expected: 8,
            actual: 4
        }
    );
}

// keep: (a) RAM bytes leave the trace only through its last handle
#[test]
fn ram_chunks_require_unique_trace_ownership() {
    let memory = Arc::new(memory(&Arc::new(trace(3, &[4, 4])), 2));
    assert_eq!(
        MemoryTrace::into_ram_chunks(Arc::clone(&memory)).unwrap_err(),
        MemoryError::InUse { handles: 1 }
    );
    assert_eq!(MemoryTrace::into_ram_chunks(memory).unwrap().cycles(), 8);
}

// keep: (e) wrong words and point dimensions return typed errors
#[test]
fn views_reject_wrong_words_and_point_dimensions() {
    let trace = Arc::new(trace(3, &[4, 4]));
    let checked = validated(&trace);
    let (_, lift) = random_lift(95);
    assert_eq!(
        inc_lift(&checked, 6, &lift).unwrap_err(),
        MemoryError::Word { word: 6, words: 6 }
    );
    for (words, point) in [(12, 0), (4, 3)] {
        assert_eq!(
            fold_words(&vec![0; words], &lift, &vec![ONE; point]).unwrap_err(),
            MemoryError::Words { words, point }
        );
    }
    assert_eq!(
        address_column(&memory(&trace, 2), &[ONE; 9]).unwrap_err(),
        MemoryError::PointLength {
            expected: 8,
            actual: 9
        }
    );
    let plan = ScatterPlan::new(checked).unwrap();
    assert_eq!(
        row_weights(&plan, RowWeight::Eq(&[ONE; 2])).unwrap_err(),
        MemoryError::PointLength {
            expected: 3,
            actual: 2
        }
    );
}

/// Each view's allocation count, after checking that only its output outlives it.
fn measure_allocations(log_t: usize) -> [usize; 5] {
    let trace = Arc::new(trace(log_t, &[2]));
    let memory = memory(&trace, 1);
    let checked = validated(&trace);
    let plan = ScatterPlan::new(Arc::clone(&checked)).unwrap();
    let (_, lift) = random_lift(96);
    let words = &trace.words[INC_WORD];
    let point = point(log_t, &mut rng(97));
    let view = |which| match which {
        0 => inc_lift(&checked, INC_WORD, &lift).unwrap(),
        1 => fold_words(words, &lift, &point[..8]).unwrap(),
        2 => address_column(&memory, &point[..2]).unwrap(),
        3 => row_weights(&plan, RowWeight::Eq(&point)).unwrap(),
        _ => row_weights(&plan, RowWeight::Next(&point)).unwrap(),
    };
    for which in 0..5 {
        drop(view(which));
    }
    let runtime_bytes = RAYON_WORKER_ALLOWANCE.bytes * rayon::current_num_threads();
    std::array::from_fn(|which| {
        let before = CountingAllocator::live_bytes();
        let measurement = AllocationMeasurement::begin();
        let output = view(which);
        let AllocationStats {
            final_bytes,
            allocs,
            peak_bytes,
        } = measurement.finish();
        let output_bytes = output.capacity() * size_of::<F128>();
        assert!(
            final_bytes <= output_bytes + runtime_bytes,
            "view {which}, log_t {log_t}: retained {final_bytes}, output {output_bytes}"
        );
        assert!((before..=before + output_bytes + runtime_bytes)
            .contains(&CountingAllocator::live_bytes()));
        assert!(peak_bytes >= output_bytes);
        allocs
    })
}

fn check_allocations(pool: &ThreadPool) {
    if pool.current_num_threads() == 1 {
        for log_t in [8, 14] {
            let counts = pool.install(|| measure_allocations(log_t));
            assert!(
                counts.iter().all(|&count| count <= 16),
                "log_t {log_t}: {counts:?}"
            );
        }
    } else {
        let [small, large] = [13, 19].map(|log_t| pool.install(|| measure_allocations(log_t)));
        let allowance = RAYON_WORKER_ALLOWANCE.allocs * pool.current_num_threads();
        for (view, (small, large)) in small.into_iter().zip(large).enumerate() {
            assert!(
                large <= small + allowance,
                "view {view}: allocation growth {small} -> {large}"
            );
        }
    }
}

// keep: (a) views allocate only their outputs and bounded scratch
allocation_tests! {
    allocations => check_allocations;
}
