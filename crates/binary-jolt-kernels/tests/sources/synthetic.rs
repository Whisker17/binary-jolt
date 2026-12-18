use crate::support::{on_pool, POOLS};
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_kernels::synth::{SynthError, SynthProfile, SyntheticTrace};
use std::collections::BTreeSet;

const PROFILES: [SynthProfile; 3] = [
    SynthProfile::Local,
    SynthProfile::AllRows,
    SynthProfile::UniformDigits,
];

// keep: (a) a profile is a function of its seed and dimensions, not of the pool
#[test]
fn profiles_depend_only_on_seed_and_dimensions() {
    for profile in PROFILES {
        let trace = |threads, seed| {
            on_pool(threads, || {
                SyntheticTrace::new(profile, 14, 1 << 12, seed).unwrap()
            })
        };
        let reference = trace(1, 91);
        for threads in POOLS {
            assert_eq!(trace(threads, 91), reference);
        }
        assert_ne!(trace(1, 92), reference);
    }
}

// keep: (c) committed indicator bits agree with the digits they commit to
#[test]
fn committed_indicators_match_their_definitions() {
    for profile in PROFILES {
        let trace = SyntheticTrace::new(profile, 12, 1 << 12, 53).unwrap();
        for (cycle, row) in trace.rows().iter().enumerate() {
            let committed = |bit: usize| (row[bit / 64] >> (bit % 64)) & 1;
            assert_eq!(trace.trace_word(5, cycle), row[0]);
            for column in 0..trace.digit_columns() {
                let digit = trace.digit(column, cycle);
                assert!(digit.is_none_or(|d| d < 1 << trace.bits(column)));
                if trace.by_row(column) {
                    assert_eq!(digit, trace.row_digit(column, trace.bytecode_index(cycle)));
                }
                if column < 12 {
                    let start = [156, 171, 186, 201, 216, 81, 96, 111, 126, 141, 66, 73][column];
                    let mut indicators = 0;
                    for d in 1..1 << trace.bits(column) {
                        let present = committed(start + d - 1);
                        assert_eq!(present, u64::from(digit == Some(d)));
                        indicators += present;
                    }
                    assert_eq!(indicators == 0, digit == Some(0));
                } else if (18..21).contains(&column) {
                    let flag = committed([80, 64, 65][column - 18]);
                    assert_eq!(digit, (flag == 1).then_some(0));
                }
            }
            assert_eq!(row[3] >> 39, 0);
        }
    }
}

// keep: (a) benchmark profiles keep their documented instruction mix and RAM locality
#[test]
fn instruction_mix_register_writes_and_ram_locality_match_profile() {
    for profile in [SynthProfile::Local, SynthProfile::AllRows] {
        let trace = SyntheticTrace::new(profile, 16, 1 << 20, 1209).unwrap();
        let mut counts = [0; 8];
        let mut local = 0_usize;
        for cycle in 0..trace.cycles() {
            let variant = trace.digit(12, cycle).unwrap();
            let present = |column| trace.digit(column, cycle).is_some();
            let events = [
                (28..35).contains(&variant),
                (35..39).contains(&variant),
                present(13),
                (12..16).contains(&variant),
                present(16),
                present(19),
                trace.trace_word(5, cycle) != 0,
                present(15),
            ];
            for (count, event) in counts.iter_mut().zip(events) {
                *count += usize::from(event);
            }
            let ram = (5..10)
                .map(|c| trace.digit(c, cycle).unwrap() << (4 * (c - 5)))
                .sum::<usize>();
            assert!(ram < 1 << 12);
            local += usize::from(present(14) && ram < 64);
        }
        for (count, expected) in counts
            .iter()
            .zip([0.25, 0.10, 0.05, 0.08, 0.12, 0.06, 0.75, 0.20])
        {
            assert!((*count as f64 / 65536.0 - expected).abs() < 0.012);
        }
        let accesses = counts[0] + counts[1];
        assert!((local as f64 / accesses as f64 - 0.90).abs() < 0.015);
    }
}

// keep: (a) the profiles visit one sixteenth or all of the bytecode rows
#[test]
fn scaled_locality_visits_one_sixteenth_or_every_bytecode_row() {
    // Four cycles per row preserves (log_t, log_rows) = (22, 20).
    for (profile, expected) in [
        (SynthProfile::Local, 1 << 8),
        (SynthProfile::AllRows, 1 << 12),
    ] {
        let trace = SyntheticTrace::new(profile, 14, 1 << 12, 173).unwrap();
        let visited: BTreeSet<_> = (0..trace.cycles())
            .map(|j| trace.bytecode_index(j))
            .collect();
        assert_eq!(visited.len(), expected);
    }
}

// keep: (a) the uniform profile has no absent, biased or row-based digits
#[test]
fn uniform_digits_are_present_and_uniform_without_row_dependence() {
    let trace = SyntheticTrace::new(SynthProfile::UniformDigits, 16, 1 << 10, 829).unwrap();
    for column in 0..21 {
        assert!(!trace.by_row(column));
        let bound = 1 << trace.bits(column);
        let mut counts = vec![0; bound];
        for cycle in 0..trace.cycles() {
            counts[trace.digit(column, cycle).unwrap()] += 1;
        }
        for count in counts {
            assert!((f64::from(count) / 65536.0 - 1.0 / bound as f64).abs() < 0.006);
        }
    }
}

// keep: (e) malformed dimensions are typed errors, and reads outside the trace are absent
#[test]
fn malformed_dimensions_columns_and_indices_are_total() {
    for (log_t, rows, expected) in [
        (0, 16, SynthError::CycleExponent { log_t: 0 }),
        (33, 16, SynthError::CycleExponent { log_t: 33 }),
        (4, 3, SynthError::BytecodeRows { rows: 3 }),
    ] {
        let trace = SyntheticTrace::new(SynthProfile::Local, log_t, rows, 0);
        assert_eq!(trace.err(), Some(expected));
    }
    let trace = SyntheticTrace::new(SynthProfile::Local, 4, 16, 0).unwrap();
    assert_eq!(trace.trace_word(trace.trace_words(), 0), 0);
    assert_eq!(trace.bytecode_word(4, 0), 0);
    assert_eq!(trace.row_digit(0, 16), None);
    assert_eq!(trace.digit(trace.digit_columns(), 0), None);
}
