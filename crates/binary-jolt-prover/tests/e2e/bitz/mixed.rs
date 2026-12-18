//! Integer records beside Keccak calls and the binary families in one program.
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, KeccakCall};
use binary_jolt_transcript::schedule::Item;

use super::{
    fixture::guest_words,
    support::{
        checked, counts,
        guest::{prepare, OPERANDS},
        integer,
        population::{advice_counts, Population},
        roundtrip, selected, Prepared, MODES, RV64IM,
    },
};

/// Proves the population and checks that the proof declares exactly its records and calls.
fn check(population: Population<'_>) -> (Prepared, Vec<u8>, Vec<Item>) {
    let prepared = population.prepare();
    let (native, log) = roundtrip(&prepared);
    let mut expected = [0; MOpcode::ALL.len()];
    for &(opcode, count) in population.integers {
        expected[opcode as usize] += count as u64;
    }
    assert_eq!(counts(&prepared, &native), expected);
    let checked = checked(&prepared, &native);
    assert_eq!(
        checked.families().keccak_ports().is_empty(),
        population.calls == 0
    );
    let integer = checked.prepared_integer().unwrap();
    assert_eq!(
        integer.plan().is_some(),
        expected.iter().any(|&count| count != 0)
    );
    assert!(integer.auxiliary().is_none());
    (prepared, native, log)
}

#[test]
fn keccak_flavours_and_every_advice_family_share_one_program() {
    let every_opcode = MOpcode::ALL.map(|opcode| (opcode, 1));
    for mode in MODES {
        let mixed = Population::new(Configuration::ALL_ON, mode);
        for flavour in KeccakCall::ALL {
            let _ = check(Population { flavour, ..mixed });
        }
        let (prepared, ..) = check(Population {
            integers: &every_opcode,
            ..mixed
        });
        // `guest_words` emits each Zbc and Xgf128 flavour once with `rd != x0`.
        assert_eq!(advice_counts(&prepared.witness), [13, 3, 3, 1, 0]);
        // Repeated classes without Keccak calls.
        let _ = check(Population {
            integers: &[
                (MOpcode::MULW, 2),
                (MOpcode::MULHU, 1),
                (MOpcode::DIVW, 3),
                (MOpcode::REMW, 1),
            ],
            log_t: 12,
            ..Population::new(
                RV64IM
                    .with(Addon::Zicclsm)
                    .with(Addon::Xgf128)
                    .with(Addon::Zbc),
                mode,
            )
        });
    }
}

#[test]
fn word_opcode_isa_edges_and_x0_keep_mixed_singleton_accounting() {
    for mode in MODES {
        for opcode in [
            MOpcode::MULW,
            MOpcode::DIVW,
            MOpcode::DIVUW,
            MOpcode::REMW,
            MOpcode::REMUW,
        ] {
            for operands in OPERANDS {
                let (prepared, native, _) = check(Population {
                    integers: &[(opcode, 1)],
                    operands: Some(operands),
                    ..Population::new(Configuration::ALL_ON, mode)
                });
                let plan = selected(&prepared, &native).unwrap();
                assert_eq!(plan.schedule.sites.outer_rounds, 0);
            }
        }
    }
}

#[test]
fn comparison_decoder_and_joint_late_profiles_keep_mixed_accounting() {
    let populations: [&[(MOpcode, usize)]; 4] = [
        &[(MOpcode::DIVUW, 1)],
        &[(MOpcode::REMW, 1)],
        &[(MOpcode::DIVW, 1), (MOpcode::REMW, 3)],
        &[(MOpcode::DIVW, 3), (MOpcode::REMW, 1)],
    ];
    for mode in MODES {
        for integers in populations {
            let (prepared, native, _) = check(Population {
                integers,
                operands: Some(((-21i64) as u64, 3)),
                ..Population::new(Configuration::ALL_ON, mode)
            });
            let checked = checked(&prepared, &native);
            let sparse = checked.sparse_geometry().unwrap();
            assert!(sparse.degrees().next().is_some());
        }
    }
}

#[test]
fn empty_and_skewed_populations_keep_coverage_and_presence() {
    for (integers, calls) in [(0, 1), (1, 0), (0, 0), (1, 5), (3, 1)] {
        for mode in MODES {
            let integers = [(MOpcode::MULW, integers)];
            let (prepared, mut native, log) = check(Population {
                integers: &integers,
                calls,
                ..Population::new(Configuration::ALL_ON, mode)
            });
            if calls != 0 {
                let before = native.len();
                let keccak = |item: &&Item| item.label.starts_with("keccak.");
                for item in log.iter().rev().filter(keccak) {
                    drop(native.drain(item.range.clone()));
                }
                assert!(native.len() < before);
                assert!(integer(&prepared, &native).is_err());
            }
        }
    }
}

#[test]
fn all_capabilities_without_records_emit_only_empty_integer_coverage() {
    for mode in MODES {
        let words = guest_words(Configuration::RV64I);
        let prepared = prepare(&words, Configuration::ALL_ON, mode);
        assert_eq!(prepared.statement.device.outputs, [0_u8; 0]);
        let (native, _) = roundtrip(&prepared);
        assert_eq!(counts(&prepared, &native), [0; 13]);
        assert!(selected(&prepared, &native).is_none());
        let checked = checked(&prepared, &native);
        let families = checked.families();
        assert_eq!(families.binary().len(), 0);
        assert_eq!(families.keccak_ports().len(), 0);
        assert!(families.exponents().iter().all(|&exponent| exponent == 0));
    }
}
