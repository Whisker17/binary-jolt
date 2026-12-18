//! The schedule, late profile and price of each integer population.
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_prover::test_programs::asm;
use binary_jolt_verifier::{
    bitz::{
        exponent::batch::{Batch, ARITY},
        piop::IntegerLayout,
        plan::{Placement, PrimeSource},
    },
    grinding::PhaseTable,
    program::ProgramMode,
    proof::stream::{ProofReads, ReadSection},
    test_utils::grind_audit::{check_realized_rows, record_with_prover},
    transcript::RecordedTranscript,
    verifier::{verify, ByteAdmission},
};
use jolt_transcript::TranscriptEvent;
use rayon::ThreadPoolBuilder;

use super::support::{
    checked, counts,
    guest::{finish, instruction, isa, multilevel, prelude, prepare, sum, OPERANDS},
    request, roundtrip, roundtrip_with_transcript, selected, MODES, RV64IM,
};

#[test]
fn every_opcode_matches_isa_edges_and_discards_x0_without_a_record() {
    for mode in MODES {
        for opcode in MOpcode::ALL {
            for (lhs, rhs) in OPERANDS {
                let mut words = prelude(lhs, rhs);
                words.extend([
                    instruction(opcode, 0),
                    instruction(opcode, 10),
                    asm::add(11, 0, 10),
                ]);
                finish(&mut words, 11);
                let prepared = prepare(&words, RV64IM, mode);
                assert_eq!(
                    prepared.statement.device.outputs,
                    isa(opcode, lhs, rhs).to_le_bytes(),
                    "{opcode:?} {lhs:#018x} {rhs:#018x}"
                );
                let (native, log) = roundtrip(&prepared);
                let mut expected = [0; MOpcode::ALL.len()];
                expected[opcode as usize] = 1;
                assert_eq!(counts(&prepared, &native), expected);

                assert!(!log
                    .iter()
                    .take_while(|i| i.label != "integer.piop.claims")
                    .any(|i| i.label == "integer.piop.round"));
                let plan = selected(&prepared, &native).unwrap();
                assert_eq!(plan.schedule.levels.len(), 1);
                assert_eq!(
                    log.iter().any(|i| i.label == "bitz.auxiliary"),
                    plan.schedule.aux.is_some()
                );
                let word = matches!(
                    opcode,
                    MOpcode::MULW | MOpcode::DIVW | MOpcode::DIVUW | MOpcode::REMW | MOpcode::REMUW
                );
                assert_eq!(
                    matches!(plan.schedule.prime, PrimeSource::Fixed { .. }),
                    word
                );
            }
        }
    }
}

// keep: (b) The plain price matches the serialized fields and bounds the hosted increments
#[test]
fn batched_prices_match_serialized_exponent_fields() {
    for (opcode, records) in [(MOpcode::MULW, 1), (MOpcode::DIVW, 3)] {
        let prepared = sum(
            &[(opcode, records)],
            (-21i64) as u64,
            3,
            ProgramMode::Public,
        );
        let (native, log, transcript) = roundtrip_with_transcript(&prepared);
        let priced = selected(&prepared, &native).unwrap();
        let exponent = log
            .iter()
            .filter(|i| {
                matches!(
                    i.label,
                    "bitz.grind" | "bitz.roots" | "bitz.children" | "bitz.leaves" | "bitz.round"
                )
            })
            .flat_map(|i| native[i.range.clone()].iter().copied())
            .collect::<Vec<_>>();
        let at_message = |label| {
            let message = TranscriptEvent::Absorb(
                log.iter()
                    .filter(|i| i.label == label)
                    .flat_map(|i| native[i.range.clone()].iter().copied())
                    .collect(),
            );
            transcript
                .events()
                .iter()
                .position(|e| *e == message)
                .unwrap()
        };
        let exponent_events = at_message("bitz.partial") + 1..at_message("bitz.leaves");
        let mut sites = transcript
            .grinds()
            .iter()
            .filter(|site| exponent_events.contains(&site.event) && site.bits != 0);
        let batch = Batch::new(&priced.schedule.levels);
        let mut at = 0;
        let mut check = |fields: usize, bits: u32| {
            at += fields * size_of::<u128>();
            if bits != 0 {
                let site = sites.next().unwrap();
                assert_eq!(site.bits, bits);
                assert_eq!(&exponent[at..at + 8], &site.nonce.unwrap().to_le_bytes());
                at += 8;
            }
        };
        check(0, batch.root_grind_bits::<RecordedTranscript>().unwrap());
        check(
            batch.asserted_root_count(),
            batch.slot_grind_bits::<RecordedTranscript>().unwrap(),
        );
        for layer in batch.layers() {
            for round in 0..layer.parent_vars() {
                check(
                    ARITY,
                    layer.round_grind_bits::<RecordedTranscript>(round).unwrap(),
                );
            }
            check(
                ARITY,
                layer.child_grind_bits::<RecordedTranscript>().unwrap(),
            );
        }
        check(batch.forest_count(), 0);
        assert!(sites.next().is_none());
        assert_eq!(at, exponent.len());
        let exponent_fields = batch.sent_values() as usize * size_of::<u128>();

        let fq_fields = log
            .iter()
            .filter(|i| i.kind == "residue")
            .map(|i| i.range.len())
            .sum::<usize>();
        let partials = log
            .iter()
            .filter(|i| i.label == "bitz.partial")
            .map(|i| i.range.len())
            .sum::<usize>();
        let native_rounds = 6 + prepared.witness.cycle_count().ilog2() as usize;
        let hosted_extra = log
            .iter()
            .filter(|i| i.label == "spartan.outer" && i.kind == "fields")
            .map(|i| i.range.len() / 16)
            .sum::<usize>()
            - 3 * native_rounds;
        let sparse_charge = priced.late.map_or(0, Placement::elements);
        let expected_extra = if opcode == MOpcode::MULW {
            0
        } else {
            // Three records round up to four. Each of the two record rounds widens by two.
            4 + 3 * 14usize.saturating_sub(native_rounds)
        };
        assert_eq!(hosted_extra, expected_extra);
        assert!(hosted_extra <= sparse_charge as usize);
        assert_eq!(
            priced.schedule.plain_bytes - sparse_charge * size_of::<u128>() as u64,
            (fq_fields + partials + exponent_fields) as u64,
            "{opcode:?}"
        );
    }
}

#[test]
fn class_populations_cover_empty_direct_general_and_every_late_profile() {
    let cases: &[&[(MOpcode, usize)]] = &[
        &[],
        &[(MOpcode::MUL, 3), (MOpcode::MULW, 1)],
        &[(MOpcode::DIVU, 3)],
        &[(MOpcode::REM, 3)],
        &[(MOpcode::REMW, 3)],
        &[(MOpcode::DIV, 3), (MOpcode::REM, 13)],
        &[(MOpcode::DIV, 13), (MOpcode::REM, 3)],
        &[
            (MOpcode::DIV, 259),
            (MOpcode::REM, 261),
            (MOpcode::DIVW, 263),
            (MOpcode::REMW, 265),
        ],
    ];
    for mode in MODES {
        for &population in cases {
            let prepared = sum(population, (-21i64) as u64, 3, mode);
            let (native, log) = roundtrip(&prepared);
            let mut expected = [0u64; MOpcode::ALL.len()];
            for &(opcode, count) in population {
                expected[opcode as usize] = count as u64;
            }
            assert_eq!(counts(&prepared, &native), expected);
            let planned = selected(&prepared, &native);
            if population.is_empty() {
                assert!(!log.iter().any(|i| i.kind == "residue"));
                assert!(planned.is_none());
                let checked = checked(&prepared, &native);
                let integer = checked.prepared_integer().unwrap();
                assert_eq!(integer.gather_draws(), 0);
                assert_eq!(integer.read_plan().len(), 0);
                continue;
            }
            let planned = planned.unwrap();
            let layout = IntegerLayout::new(&expected).unwrap();
            let log_records = |opcode| {
                layout
                    .m_blocks()
                    .find(|&(op, _)| op == opcode)
                    .unwrap()
                    .1
                    .log_capacity as u8
            };

            match population[0].0 {
                MOpcode::MUL => {
                    assert!(planned.late.is_none());
                    assert_eq!(
                        checked(&prepared, &native)
                            .sparse_geometry()
                            .unwrap()
                            .degrees()
                            .count(),
                        0
                    );
                }
                MOpcode::DIVU => {
                    assert!(
                        matches!(planned.late, Some(Placement::ComparisonOnly { comparison }) if comparison.log_records == log_records(MOpcode::DIVU))
                    );
                }
                MOpcode::REM | MOpcode::REMW => {
                    let bits = if population[0].0 == MOpcode::REM {
                        6
                    } else {
                        5
                    };
                    assert!(
                        matches!(planned.late, Some(Placement::JointLate { comparison: None, decoder }) if decoder.log_records == log_records(population[0].0) && decoder.bit_rounds == bits)
                    );
                }
                _ => {
                    assert_eq!(population[0].0, MOpcode::DIV);
                    assert!(
                        matches!(planned.late, Some(Placement::JointLate { comparison: Some(comparison), decoder }) if comparison.log_records == log_records(MOpcode::DIV) && decoder.log_records == log_records(MOpcode::REM))
                    );
                }
            }
        }
    }
}

// keep: (d) the recorded public and committed auxiliary sessions match the WHIR schedule
#[test]
fn canonical_multilevel_division_authenticates_the_auxiliary_root() {
    ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            for mode in MODES {
                let prepared = multilevel(mode);
                let (native, log, prover) = roundtrip_with_transcript(&prepared);
                let mut expected = [0; MOpcode::ALL.len()];
                expected[MOpcode::DIV as usize] = 16_384;
                assert_eq!(counts(&prepared, &native), expected);
                let planned = selected(&prepared, &native).unwrap();
                assert!(matches!(
                    planned.schedule.prime,
                    PrimeSource::Sampled { .. }
                ));
                let levels: Vec<_> = planned
                    .schedule
                    .levels
                    .as_slice()
                    .iter()
                    .map(|level| (level.n(), level.r(), level.is_terminal()))
                    .collect();
                assert_eq!(
                    levels,
                    [
                        (23, 10, false),
                        (20, 10, false),
                        (17, 10, false),
                        (14, 10, true)
                    ]
                );
                let commitment = log.iter().find(|i| i.label == "bitz.auxiliary").unwrap();
                assert!(!commitment.range.is_empty());
                let preprocessing = prepared.preprocessing.verifier();
                let statement = &prepared.statement;
                let reads = ProofReads::capture(|| {
                    verify(request(&prepared, &native, ByteAdmission::Integer))
                })
                .unwrap();
                assert!(reads.section_start(ReadSection::AuxiliaryOpening).unwrap() < native.len());
                let phases =
                    record_with_prover(preprocessing, statement, &native, Some(&prover)).unwrap();
                let checked = checked(&prepared, &native);
                let table = PhaseTable::for_checked(&checked).unwrap();
                let _ = check_realized_rows(table.priced_rows(), &phases, &prover).unwrap();
            }
        });
}
