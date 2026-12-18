#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::wildcard_enum_match_arm,
    clippy::panic,
    reason = "tests index finite catalog fixtures and assert valid setup"
)]

use binary_jolt_arith::integer::{MOpcode, Record, RecordFlag, RecordWord, ViewKind, Width};
use binary_jolt_integer::Modulus;
use jolt_field::{One, F128};
use jolt_transcript::ScriptedTranscript;

use super::*;
use crate::bitz::bridge::claims::SourceId;
use crate::bitz::exponent::claims::{parity_claim, ClaimKind, PartialParity};
use crate::bitz::plan::{BitzVersion, Levels};
use crate::points::equality_table;
use crate::snapshot::SnapshotIdentity;
use crate::transcript::BinaryJoltTranscript;

#[path = "tile_tests.rs"]
mod tile_tests;

#[path = "size_tests.rs"]
mod size_tests;

fn element(seed: u128) -> F128 {
    F128::from_raw(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
}

fn boolean(index: usize, len: usize) -> Vec<F128> {
    (0..len)
        .map(|bit| F128::from_raw(((index >> bit) & 1) as u128))
        .collect()
}

fn session() -> BinaryJoltTranscript {
    SnapshotIdentity::commit_session(5).unwrap()
}

fn layout(opcode: MOpcode, count: u64) -> IntegerLayout {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[opcode as usize] = count;
    IntegerLayout::new(&counts).unwrap()
}

fn levels(layout: &IntegerLayout) -> Levels {
    Levels::checked(
        layout.log_bits() as u8,
        &[layout.log_bits().min(8) as u8],
        &BitzVersion::DEFAULT,
    )
    .unwrap()
}

// keep: (d) The prepared split order matches runtime term sizing on the scoped acceptance corpus.
#[test]
fn combined_class_plan_matches_runtime_sizing() {
    use crate::bitz::{
        piop::{BigintCounts, RecordCounts},
        plan::plan_bigint_records,
    };

    let corpus = [
        [810_711, 331, 2656, 332, 0, 0, 0, 0, 0, 0],
        [405_945, 167, 1328, 166, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [124_587, 51, 408, 51, 0, 0, 0, 0, 120_094, 11],
        [132_558, 55, 424, 56, 0, 0, 0, 0, 4230, 0],
        [64_929, 27, 208, 26, 0, 0, 0, 0, 0, 0],
        [48_871, 20, 160, 20, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [813_740, 333, 2672, 334, 0, 0, 0, 0, 0, 0],
        [199_275, 82, 648, 81, 0, 0, 0, 0, 0, 0],
        [24_903, 10, 88, 11, 0, 0, 0, 0, 0, 0],
        [65_497, 27, 208, 26, 0, 0, 0, 0, 0, 0],
        [97_927, 40, 320, 40, 0, 0, 0, 0, 63_565, 3],
        [26_904, 11, 88, 11, 0, 0, 0, 0, 0, 0],
        [399_148, 163, 1312, 164, 0, 0, 0, 0, 0, 0],
        [13_157, 6, 40, 5, 0, 0, 0, 0, 0, 0],
    ];
    let m_counts = RecordCounts::default();
    for counts in corpus {
        let Some(plan) = plan_bigint_records(&m_counts, &counts, 26).unwrap() else {
            assert_eq!(counts, BigintCounts::default());
            continue;
        };
        let layout = IntegerLayout::from_bigint_plan(&m_counts, &counts, &plan.layout).unwrap();
        let levels = &plan.schedule.levels;
        let terms = levels
            .as_slice()
            .iter()
            .enumerate()
            .flat_map(|(table, level)| {
                std::iter::once((table, level.rows()))
                    .chain(level.right().map(|right| (table + 1, 1 << right.row_log())))
            });
        let old = compile::claim_classes(&layout, levels, terms).unwrap();
        assert_eq!(
            LeafSchedule::new(&layout, levels).unwrap().combined_classes,
            old
        );
    }
}

fn records(opcode: MOpcode) -> Vec<Record> {
    vec![
        opcode.encode(u64::MAX - 8, 7),
        opcode.encode(17, 0),
        opcode.encode(1 << 63, u64::MAX),
    ]
}

fn logical_bits(layout: &IntegerLayout, records: &[Record]) -> Vec<bool> {
    catalog_bits(layout, |_| records)
}

fn catalog_bits<'a>(
    layout: &IntegerLayout,
    records: impl Fn(MOpcode) -> &'a [Record],
) -> Vec<bool> {
    let mut bits = vec![false; 1 << layout.log_bits()];
    for rectangle in layout.rectangles() {
        let block = layout.blocks()[rectangle.block];
        let opcode = block.opcode().unwrap();
        for slot in 0..1 << block.log_capacity {
            let record = records(opcode)
                .get(layout.rank_start(rectangle.block) as usize + slot)
                .copied()
                .unwrap_or_else(|| opcode.dummy());
            for view in opcode.class().views() {
                let value = view.kind.value(opcode.width(), &record);
                for bit in 0..view.kind.width(opcode.width()) {
                    let logical = view.offset + bit;
                    if logical >= rectangle.first_bit
                        && logical - rectangle.first_bit < 1 << rectangle.log_width
                    {
                        let index = rectangle.offset as usize
                            + (slot << rectangle.log_width)
                            + (logical - rectangle.first_bit) as usize;
                        bits[index] = value >> bit & 1 != 0;
                    }
                }
            }
        }
    }
    bits
}

fn term_value(term: &TensorTerm, bits: &[bool]) -> F128 {
    let columns = equality_table(&term.columns).unwrap();
    bits.iter()
        .enumerate()
        .filter(|(_, &bit)| bit)
        .map(|(index, _)| term.rows[index % term.rows.len()] * columns[index / term.rows.len()])
        .sum()
}

fn word(class: PieceClass, record: &Record) -> u64 {
    match class {
        PieceClass::Native { source, .. } => match source {
            SourceId::Rs1Value => record.rs1,
            SourceId::Rs2Value => record.rs2,
            SourceId::RdOut => record.rd,
            SourceId::ShouldBranch => u64::from(record.zero_divisor),
            SourceId::JalrLowBit => u64::from(record.overflow),
            SourceId::KeysDiffer => u64::from(record.keys_differ),
            _ => panic!("not a logical catalog source"),
        },
        PieceClass::Advice(_) => record.advice,
        PieceClass::Quotient(opcode) => ViewKind::Quotient.value(opcode.width(), record),
        PieceClass::Gap(opcode) => {
            ViewKind::GapWithZero.value(opcode.width(), record) & (opcode.width().mask() >> 1)
        }
        PieceClass::Auxiliary(_)
        | PieceClass::BigintAdvice { .. }
        | PieceClass::BigintNative { .. } => {
            panic!("expected an M source")
        }
    }
}

// keep: (c) Catalogue words agree with independent opcode sources
#[test]
fn leaf_source_correspondence_reconstructs_every_catalogue_bit() {
    for opcode in MOpcode::ALL {
        for flags in 0..8u8 {
            let record = Record {
                rs1: 0x1234_5678_ffff_fff1,
                rs2: 0x9abc_def0_0000_0003,
                rd: 0xfedc_ba98_7654_3210,
                advice: 0x0123_4567_89ab_cdef,
                position: flags * 9,
                zero_divisor: flags & 1 != 0,
                overflow: flags & 2 != 0,
                keys_differ: flags & 4 != 0,
            };
            let sources = [
                RecordWord::Rs1,
                RecordWord::Rs2,
                RecordWord::Rd,
                RecordWord::Advice,
            ]
            .into_iter()
            .map(LeafSource::Word)
            .chain(RecordFlag::ALL.into_iter().map(LeafSource::Flag))
            .chain([LeafSource::Quotient, LeafSource::Gap]);
            for source in sources {
                let class = source.class(opcode);
                assert_eq!(LeafSource::of_class(class), Some((opcode, source)));
                let expected = match source {
                    LeafSource::Word(word) => {
                        ViewKind::Word(word).value(Width::DOUBLEWORD, &record)
                    }
                    LeafSource::Flag(flag) => ViewKind::Flag(flag).value(opcode.width(), &record),
                    LeafSource::Quotient => ViewKind::Quotient.value(opcode.width(), &record),
                    LeafSource::Gap => {
                        ViewKind::GapWithZero.value(opcode.width(), &record)
                            & (opcode.width().mask() >> 1)
                    }
                };
                assert_eq!(word(class, &record), expected, "{opcode:?} {source:?}");
            }
            for view in opcode.class().views() {
                let value = view.kind.value(opcode.width(), &record);
                for bit in 0..view.kind.width(opcode.width()) {
                    let read = view.kind.read(opcode.width(), bit).unwrap();
                    let reconstructed = LeafSource::reads(read).fold(0, |sum, (source, bit)| {
                        sum ^ ((word(source.class(opcode), &record) >> bit) & 1)
                    });
                    assert_eq!(
                        reconstructed,
                        value >> bit & 1,
                        "{opcode:?} {view:?} bit {bit}"
                    );
                }
            }
        }
    }
}

fn piece_value(piece: &Piece, records: &[Record], auxiliaries: &[Vec<bool>]) -> F128 {
    match &piece.weight {
        PieceWeight::Original(omega) => records
            .iter()
            .enumerate()
            .map(|(record, value)| {
                let log = records.len().next_power_of_two().ilog2() as usize;
                let r = boolean(record, log);
                let word = word(piece.class, value);
                (0..64)
                    .filter(|bit| word >> bit & 1 != 0)
                    .map(|bit| omega.evaluate(&r, &boolean(bit, 6)).unwrap())
                    .sum::<F128>()
            })
            .sum(),
        PieceWeight::Auxiliary(terms) => terms
            .iter()
            .map(|term| term_value(term, &auxiliaries[term.table - 1]))
            .sum(),
        PieceWeight::Offsets(_) => panic!("expected an M source"),
    }
}

fn split_values(compiled: &CompiledLeaves, records: &[Record], aux: &[Vec<bool>]) -> Vec<F128> {
    compiled
        .claims()
        .iter()
        .filter(|claim| claim.pieces().len() > 1)
        .flat_map(|claim| {
            claim
                .pieces()
                .iter()
                .map(|piece| piece_value(piece, records, aux))
        })
        .collect()
}

// keep: (c) Shared-row weights agree with catalogue bits
#[test]
fn shared_leaf_compiler_matches_each_catalogue_source() {
    let counts = [3; MOpcode::ALL.len()];
    let layout = IntegerLayout::from_shared(&counts, 6, 9).unwrap();
    let records = MOpcode::ALL.map(|opcode| {
        [
            opcode.encode(u64::MAX - 30, 7),
            opcode.encode(1 << (opcode.width().bits() - 1), u64::MAX),
            opcode.encode(17, 0),
        ]
    });
    for row_log in [8u8, 9, 12] {
        let levels =
            Levels::checked(layout.log_bits() as u8, &[row_log], &BitzVersion::DEFAULT).unwrap();
        let term = TensorTerm {
            table: 0,
            rows: (0..1u128 << row_log).map(|i| element(i + 401)).collect(),
            columns: (0..layout.log_bits() - usize::from(row_log))
                .map(|i| element(i as u128 + 733))
                .collect(),
        };
        let columns = equality_table(&term.columns).unwrap();
        let compiled = compile(
            &layout,
            &levels,
            &[BitClaim {
                kind: ClaimKind::LeftLeaf,
                level: 0,
                terms: vec![term.clone()],
                value: F128::default(),
            }],
        )
        .unwrap();
        let mut from_sources = F128::default();
        let mut from_views = F128::default();
        let claim = &compiled.claims()[0];
        for (opcode, _) in layout.m_blocks() {
            for i in 0..4 {
                let mut expected = Vec::<(PieceClass, usize, F128)>::new();
                if let Some(record) = records[opcode as usize].get(i) {
                    for view in opcode.class().views() {
                        let word = view.kind.value(opcode.width(), record);
                        for bit in 0..view.kind.width(opcode.width()) {
                            let class = opcode as usize;
                            let rank = if i < 2 {
                                2 * class + i
                            } else {
                                2 * MOpcode::ALL.len() + class
                            };
                            let index = rank * 512 + (view.offset + bit) as usize;
                            let weight = term.rows[index & (term.rows.len() - 1)]
                                * columns[index >> row_log];
                            if word >> bit & 1 != 0 {
                                from_views += weight;
                            }
                            for (source, source_bit) in
                                LeafSource::reads(view.kind.read(opcode.width(), bit).unwrap())
                            {
                                expected.push((source.class(opcode), source_bit, weight));
                            }
                        }
                    }
                }
                for piece in claim.pieces().iter().filter(|piece| {
                    LeafSource::of_class(piece.class)
                        .is_some_and(|(piece_opcode, _)| piece_opcode == opcode)
                }) {
                    let PieceWeight::Original(omega) = &piece.weight else {
                        panic!("expected a shared original source");
                    };
                    let rank = boolean(i, 2);
                    let actual_word = records[opcode as usize]
                        .get(i)
                        .map(|record| word(piece.class, record))
                        .unwrap_or_default();
                    for bit in 0..64 {
                        let actual = omega.evaluate(&rank, &boolean(bit, 6)).unwrap();
                        let want = expected
                            .iter()
                            .filter(|&&(class, source_bit, _)| {
                                class == piece.class && source_bit == bit
                            })
                            .map(|&(_, _, weight)| weight)
                            .sum::<F128>();
                        assert_eq!(actual, want, "{opcode:?} {row_log} {i} {bit}");
                        if actual_word >> bit & 1 != 0 {
                            from_sources += actual;
                        }
                    }
                }
            }
        }
        assert_eq!(from_views, from_sources);
    }
}

// keep: (c) Query factors agree with the rectangle's multilinear extension
#[test]
fn query_factors_keep_low_coordinate_first_and_the_target() {
    let layout = layout(MOpcode::MULW, 1);
    Modulus::new((1u128 << 116) + 33)
        .unwrap()
        .with_proof_prime(|fq| {
            let point = (0..layout.log_bits())
                .map(|i| fq.reduce_u128(2 + i as u128))
                .collect::<Vec<_>>();
            let target = fq.reduce_u128(97);
            let query = LogicalBitQuery {
                point: point.clone(),
                value: target,
            };
            let adapted = query_tensor(&fq, &layout, &query).unwrap();
            assert_eq!(adapted.target, target);
            assert_eq!(adapted.tensor.len_log(), layout.log_bits());
            let table = adapted.tensor.table(&fq, 0..point.len());
            for (index, &value) in table.iter().enumerate() {
                let expected = point.iter().enumerate().fold(fq.one(), |value, (bit, &r)| {
                    fq.mul(
                        value,
                        if index >> bit & 1 == 1 {
                            r
                        } else {
                            fq.sub(fq.one(), r)
                        },
                    )
                });
                assert_eq!(value, expected);
            }
            assert_eq!(
                query_tensor(
                    &fq,
                    &layout,
                    &LogicalBitQuery {
                        point: vec![],
                        value: target
                    }
                ),
                Err(LeavesError::Dimension)
            );
        });
}

// keep: (c) Catalogue splits close after public dummy subtraction
#[test]
fn every_opcode_closes_on_catalog_sources_with_public_dummy_subtraction() {
    let expected_counts = [4, 4, 4, 4, 6, 5, 6, 5, 4, 6, 5, 6, 5];
    for (opcode, expected) in MOpcode::ALL.into_iter().zip(expected_counts) {
        let layout = layout(opcode, 3);
        let levels = levels(&layout);
        let records = records(opcode);
        let bits = logical_bits(&layout, &records);
        for row_log in [1, 7.min(layout.log_bits()), layout.log_bits().min(12)] {
            let term = TensorTerm {
                table: 0,
                rows: (0..1 << row_log).map(|i| element(i as u128 + 7)).collect(),
                columns: (0..layout.log_bits() - row_log)
                    .map(|i| element(i as u128 + 39))
                    .collect(),
            };
            let value = term_value(&term, &bits);
            let claim = BitClaim {
                kind: ClaimKind::LeftLeaf,
                level: 0,
                terms: vec![term],
                value,
            };
            assert_eq!(
                split_count(&layout, &levels, &claim).unwrap(),
                expected,
                "{opcode:?}"
            );
            let compiled = compile(&layout, &levels, &[claim]).unwrap();
            assert_eq!(compiled.split_count(), expected);
            let splits = split_values(&compiled, &records, &[]);
            let bound = compiled.bind(&splits, &mut session()).unwrap();
            assert!(bound
                .pieces()
                .iter()
                .all(|piece| piece.value == piece_value(&piece.piece, &records, &[])));
            let normalized = bound
                .normalize(|decoder| {
                    if matches!(opcode, MOpcode::REM | MOpcode::REMW) {
                        assert_eq!(decoder.len(), 2);
                    } else {
                        assert_eq!(decoder, []);
                    }
                    Ok(SparseEndpoints::default())
                })
                .unwrap();
            assert!(normalized
                .native
                .iter()
                .any(|endpoint| endpoint.claim.source == SourceId::RdOut));
            assert!(normalized
                .native
                .iter()
                .all(
                    |endpoint| endpoint.claim.source.shape() != SourceShape::Scalar
                        || endpoint.claim.omega.is_scalar()
                ));
        }
    }
}

// Contract the compiled source tables directly with Boolean record words.
// The independent target below is the catalog's defining logical-bit sum.
fn mixed_source_value(piece: &Piece, records: &[Record]) -> F128 {
    let PieceWeight::Original(omega) = &piece.weight else {
        panic!("table-0 fixture");
    };
    omega
        .table_tensors()
        .iter()
        .map(|tensor| {
            let high = equality_table(tensor.point()).unwrap();
            records
                .iter()
                .enumerate()
                .filter_map(|(record, value)| {
                    let relative = record.checked_sub(tensor.start())?;
                    let high_weight = high.get(relative >> tensor.low_log())?;
                    let row = tensor
                        .table()
                        .chunks_exact(tensor.bits().width())
                        .nth(relative % tensor.low_records())?;
                    let word = word(piece.class, value);
                    let dot: F128 = row
                        .iter()
                        .enumerate()
                        .filter(|(bit, _)| word >> bit & 1 != 0)
                        .map(|(_, &weight)| weight)
                        .sum();
                    Some(tensor.coefficient * *high_weight * dot)
                })
                .sum::<F128>()
        })
        .sum()
}

// keep: (c) Mixed row-12 source weights reconstruct catalogue bits
#[test]
fn mixed_row12_narrow_lifts_preserve_weighted_sources() {
    for (mul, count, tail, live, log_bits, gap_windows) in [
        (MOpcode::MULW, 64, MOpcode::REMW, 128, 15, 2),
        (MOpcode::MULW, 64, MOpcode::REMW, 127, 15, 7),
        (MOpcode::MULW, 128, MOpcode::REMW, 129, 16, 2),
        (MOpcode::MULW, 256, MOpcode::REMW, 257, 17, 2),
        (MOpcode::MUL, 64, MOpcode::REM, 128, 16, 1),
        (MOpcode::MUL, 64, MOpcode::DIV, 128, 16, 0),
        (MOpcode::MUL, 64, MOpcode::DIVU, 128, 16, 0),
        (MOpcode::MUL, 64, MOpcode::REMU, 128, 16, 0),
        (MOpcode::MULW, 64, MOpcode::DIVW, 128, 15, 0),
        (MOpcode::MULW, 64, MOpcode::DIVUW, 128, 15, 0),
        (MOpcode::MULW, 64, MOpcode::REMUW, 128, 15, 0),
    ] {
        let mut counts = [0; MOpcode::ALL.len()];
        counts[mul as usize] = count;
        counts[tail as usize] = live;
        let layout = IntegerLayout::new(&counts).unwrap();
        assert_eq!(layout.log_bits(), log_bits);
        let levels = Levels::checked(log_bits as u8, &[12], &BitzVersion::DEFAULT).unwrap();
        let records = MOpcode::ALL.map(|opcode| {
            (0..counts[opcode as usize])
                .map(|slot| {
                    let magnitude = slot * 19 + 3;
                    let rs1 = if slot & 4 == 0 {
                        magnitude
                    } else {
                        magnitude.wrapping_neg()
                    };
                    let rs2 = if slot % 17 == 0 {
                        0
                    } else {
                        slot % 13 + 2 + (slot >> 6) * 7
                    };
                    opcode.encode(rs1, rs2)
                })
                .collect::<Vec<_>>()
        });
        let bits = catalog_bits(&layout, |opcode| &records[opcode as usize]);
        let term = TensorTerm {
            table: 0,
            rows: (0..1 << 12).map(|i| element(i + 7)).collect(),
            columns: (0..log_bits - 12)
                .map(|i| element(i as u128 + 39))
                .collect(),
        };
        let value = term_value(&term, &bits);
        let claim = BitClaim {
            kind: ClaimKind::LeftLeaf,
            level: 0,
            terms: vec![term],
            value,
        };
        let expected_splits = match tail {
            MOpcode::REM | MOpcode::REMW | MOpcode::DIV | MOpcode::DIVW => 10,
            _ => 9,
        };
        assert_eq!(
            split_count(&layout, &levels, &claim).unwrap(),
            expected_splits
        );
        let compiled = compile(&layout, &levels, &[claim]).unwrap();
        assert_eq!(compiled.split_count(), expected_splits);
        let aggregate = &compiled.claims()[0];
        let mut splits = Vec::new();
        for piece in aggregate.pieces() {
            let opcode = match piece.class {
                PieceClass::Native { opcode, .. }
                | PieceClass::Advice(opcode)
                | PieceClass::Quotient(opcode)
                | PieceClass::Gap(opcode) => opcode,
                PieceClass::Auxiliary(_)
                | PieceClass::BigintAdvice { .. }
                | PieceClass::BigintNative { .. } => {
                    panic!("expected an M source")
                }
            };
            let PieceWeight::Original(omega) = &piece.weight else {
                panic!("table-0 fixture");
            };
            assert!(omega
                .table_tensors()
                .iter()
                .all(|tensor| tensor.table().len() <= 4096));
            if piece.class == PieceClass::Gap(tail) {
                assert_eq!(omega.table_tensors().len(), gap_windows);
            }
            splits.push(mixed_source_value(piece, &records[opcode as usize]));
        }
        assert_eq!(
            aggregate.constant() + splits.iter().copied().sum::<F128>(),
            value,
            "{tail:?}, {live} live records"
        );
        assert!(compiled.bind(&splits, &mut session()).is_ok());
    }
}

// keep: (d) Parity splits follow the protocol's table order
#[test]
fn parity_routes_by_table_in_one_and_multiple_levels() {
    let layout = layout(MOpcode::MUL, 3);
    let records = records(MOpcode::MUL);
    let bits = logical_bits(&layout, &records);
    let row_log = 8;
    let parities = (0..1 << row_log).map(|i| i % 3 == 0).collect::<Vec<_>>();
    let kappa = (0..layout.log_bits() - row_log)
        .map(|i| element(i as u128 + 70))
        .collect::<Vec<_>>();
    let partials = bits
        .chunks_exact(1 << row_log)
        .map(|column| {
            u128::from(
                column
                    .iter()
                    .zip(&parities)
                    .filter(|(_, &parity)| parity)
                    .filter(|(&bit, _)| bit)
                    .count()
                    % 2
                    == 1,
            )
        })
        .collect::<Vec<_>>();
    let columns = equality_table(&kappa).unwrap();
    let one = Levels::checked(
        layout.log_bits() as u8,
        &[row_log as u8],
        &BitzVersion::DEFAULT,
    )
    .unwrap();
    let disclosed = parity_claim(
        0,
        &parities,
        &kappa,
        PartialParity::Disclosed {
            partials: &partials,
            column_weights: &columns,
        },
    );
    let compiled = compile(&layout, &one, &[disclosed]).unwrap();
    assert!(compiled.claims()[0]
        .pieces()
        .iter()
        .all(|piece| !matches!(piece.class, PieceClass::Auxiliary(_))));
    let splits = split_values(&compiled, &records, &[]);
    let _ = compiled.bind(&splits, &mut session()).unwrap();

    let multiple = Levels::checked(
        layout.log_bits() as u8,
        &[row_log as u8, 8],
        &BitzVersion::DEFAULT,
    )
    .unwrap();
    let committed = parity_claim(0, &parities, &kappa, PartialParity::Committed);
    let mut aux = vec![false; partials.len() * 128];
    for (column, partial) in partials.iter().enumerate() {
        aux[column * 128] = partial & 1 == 1;
    }
    let compiled = compile(&layout, &multiple, std::slice::from_ref(&committed)).unwrap();
    assert_eq!(split_count(&layout, &multiple, &committed).unwrap(), 5);
    let splits = split_values(&compiled, &records, &[aux]);
    let bound = compiled.bind(&splits, &mut session()).unwrap();
    assert!(bound
        .pieces()
        .iter()
        .any(|piece| piece.piece.class == PieceClass::Auxiliary(1)));
}

// keep: (e) Leaf binding rejects redistributed aggregate targets
#[test]
fn split_tampering_cannot_copy_an_aggregate_target_into_its_sources() {
    let layout = layout(MOpcode::DIV, 3);
    let levels = levels(&layout);
    let records = records(MOpcode::DIV);
    let term = TensorTerm {
        table: 0,
        rows: (0..256).map(|i| element(i + 4)).collect(),
        columns: vec![element(8); layout.log_bits() - 8],
    };
    let value = term_value(&term, &logical_bits(&layout, &records));
    let claim = BitClaim {
        kind: ClaimKind::Parity,
        level: 0,
        terms: vec![term],
        value,
    };
    let compiled = compile(&layout, &levels, &[claim]).unwrap();
    let splits = split_values(&compiled, &records, &[]);
    let mut keep_sum = splits.clone();
    keep_sum[0] += element(491);
    keep_sum[1] += element(491);
    let bound = compiled.clone().bind(&keep_sum, &mut session()).unwrap();
    assert_eq!(
        bound
            .pieces()
            .iter()
            .filter(|piece| piece.value != piece_value(&piece.piece, &records, &[]))
            .count(),
        2
    );
    let mut break_sum = splits;
    break_sum[0] += F128::one();
    assert_eq!(
        compiled.clone().bind(&break_sum, &mut session()),
        Err(LeavesError::SplitSum { claim: 0 })
    );
    assert!(matches!(
        compiled.bind(&[], &mut session()),
        Err(LeavesError::SplitCount { .. })
    ));
}

// keep: (e) Leaf binding rejects cancellation across tables
#[test]
fn combined_splits_match_defining_sums_and_reject_cross_table_cancellation() {
    let layout = layout(MOpcode::MUL, 3);
    let levels = Levels::checked(layout.log_bits() as u8, &[8, 8], &BitzVersion::DEFAULT).unwrap();
    let records = records(MOpcode::MUL);
    let tables = [
        logical_bits(&layout, &records),
        (0..1 << levels.aux_layout().tables()[0].log_bits())
            .map(|index| index % 5 <= 1)
            .collect(),
    ];
    let term = |table: usize, row_log: u32, point_seed: u128, row_seed: u128| TensorTerm {
        table,
        rows: (0..1 << row_log)
            .map(|row| element(row_seed + row))
            .collect(),
        columns: (0..tables[table].len().ilog2() - row_log)
            .map(|column| element(point_seed + u128::from(column)))
            .collect(),
    };
    let equation = |kind, level, terms: Vec<TensorTerm>| BitClaim {
        kind,
        level,
        value: terms
            .iter()
            .map(|term| term_value(term, &tables[term.table]))
            .sum(),
        terms,
    };
    let boolean_rows = |mut term: TensorTerm| {
        for (index, row) in term.rows.iter_mut().enumerate() {
            *row = F128::from_raw(u128::from(index % 3 == 0));
        }
        term
    };
    let mut claims = [
        equation(ClaimKind::LeftLeaf, 0, vec![term(0, 8, 13, 61)]),
        equation(ClaimKind::RightLeaf, 0, vec![term(1, 7, 52, 71)]),
        equation(
            ClaimKind::Parity,
            0,
            vec![boolean_rows(term(0, 8, 13, 87)), term(1, 7, 13, 23)],
        ),
        equation(ClaimKind::LeftLeaf, 1, vec![term(1, 8, 21, 77)]),
        equation(ClaimKind::Parity, 1, vec![term(1, 8, 21, 95)]),
    ];
    let coefficients = [
        F128::from_raw(0),
        element(2),
        element(3),
        element(4),
        element(5),
    ];
    let compile = |claims: &[BitClaim]| {
        combine(
            &layout,
            &levels,
            claims,
            &mut ScriptedTranscript::with_script(session(), coefficients.to_vec()),
        )
        .unwrap()
    };
    let compiled = compile(&claims);
    let aggregate = &compiled.claims()[0];
    let expected = claims
        .iter()
        .zip(coefficients)
        .map(|(claim, coefficient)| claim.value * coefficient)
        .sum::<F128>();
    assert_eq!(aggregate.value(), expected);
    assert_eq!(compiled.split_count(), 5);
    let auxiliary = aggregate
        .pieces()
        .iter()
        .find(|piece| piece.class == PieceClass::Auxiliary(1))
        .unwrap();
    let PieceWeight::Auxiliary(terms) = &auxiliary.weight else {
        panic!("auxiliary claim has original-source weights")
    };
    assert_eq!(terms.len(), 3);
    let splits = split_values(&compiled, &records, &tables[1..]);
    let bound = compiled.bind(&splits, &mut session()).unwrap();
    assert_eq!(bound.pieces().len(), 5);

    let delta = element(97);
    claims[0].value += delta;
    claims[1].value += delta;
    assert_eq!(
        compile(&claims).bind(&splits, &mut session()),
        Err(LeavesError::SplitSum { claim: 0 })
    );
}

mod normalization;
