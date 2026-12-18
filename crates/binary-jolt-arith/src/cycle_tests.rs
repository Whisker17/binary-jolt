#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures fail loudly and index fixed-size arrays"
)]

use binary_jolt_isa::decode_instruction as decode_binary_instruction;
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
    RV64IMAC_JOLT,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::{BitsBuilder, CycleFacts, WitnessError};
use crate::bytecode::{Bytecode, BytecodeColumn, BytecodeRow, INSTRUCTION_BYTES};
use crate::decode::{eval, load_form, shift_form, store_form, Source, Sources};
use crate::layout::{set_bit, BitsRow, Chunk, Layout};
use crate::variant::{AccessKind, ShiftKind, Variant};
use crate::words::{BaseWords, LaneWitness, Words};

fn program(layout: &Layout) -> Bytecode {
    let words = [
        0x0020_81b3,
        0x0020_f1b3,
        0x0020_b1b3,
        0x0020_b1b3,
        0x0020_b1b3,
        0x0020_8463,
        0x0020_c1b3,
        0x0020_b023,
        0x0010_8193,
        0x0010_9193,
        0x0010_9193,
        0x0030_8183,
        0x0020_9323,
        0x0010_8067,
        0xfe20_9ce3,
        0x0010_0073,
    ];
    let instructions: Vec<SourceInstruction> = words
        .iter()
        .enumerate()
        .map(|(i, word)| {
            decode_binary_instruction(
                *word,
                0x1000 + 4 * i as u64,
                false,
                &layout.configuration().source_profile(),
            )
            .unwrap()
        })
        .collect();
    Bytecode::preprocess(&instructions, layout).unwrap()
}

fn facts(index: u32, rs1: u64, rs2: u64, post: u64) -> CycleFacts {
    let (rs1_value, rs2_value) = if matches!(index, 7 | 9 | 10 | 11 | 12 | 13) {
        (0, rs1)
    } else {
        (rs1, rs2)
    };
    let store_value = if matches!(index, 7 | 12) { rs2 } else { 0 };
    CycleFacts {
        bytecode_index: index,
        rs1_value,
        rs2_value,
        rd_pre_value: store_value,
        rd_post_value: if matches!(index, 7 | 12) {
            store_value
        } else {
            post
        },
        next_pc: 0x1004 + u64::from(index) * INSTRUCTION_BYTES,
        ..CycleFacts::default()
    }
}

fn cases() -> [(CycleFacts, BitsRow); 15] {
    [
        (facts(0, 1, 1, 2), [2, 0, 0, 0]),
        (facts(1, 3, 5, 1), [1, 0x0000_0001_0000_0000, 0, 0]),
        (facts(2, 1, 2, 1), [1, 0x0000_0002_0001_0004, 0, 0]),
        (facts(3, 6, 5, 0), [0, 0x0000_0004_0001_0004, 0, 0]),
        (facts(4, 2, 1, 0), [0, 0x0000_0008_0001_0004, 0, 0]),
        (facts(5, 1, 2, 0), [0, 0x0000_0010_0001_0004, 0, 0]),
        (facts(6, 1, 2, 3), [3, 0x0000_0020_0000_0000, 0, 0]),
        (
            CycleFacts {
                ram_word_index: 1,
                ram_post_value: 5,
                ..facts(7, 8, 5, 0)
            },
            [5, 0x0000_0040_0002_0000, 0, 0],
        ),
        (facts(8, 0, 0, 1), [1, 0x0000_0080_0000_0000, 0, 0]),
        (facts(9, 1, 0, 2), [2, 0x0000_0100_0000_0004, 0, 0]),
        (facts(10, 1, 0, 2), [2, 0x0000_0200_0000_0004, 0, 0]),
        (
            CycleFacts {
                rd_pre_value: 7,
                ram_word_index: 1,
                ram_pre_value: 0x8000_0000,
                ram_post_value: u64::MAX,
                ..facts(11, 8, 0, 0xffff_ffff_ffff_ff80)
            },
            [0xffff_ffff_ffff_ff87, 0x0000_0400_0002_0010, 0, 0],
        ),
        (
            CycleFacts {
                ram_word_index: 1,
                ram_pre_value: 0x1122_3344_5566_7788,
                ram_post_value: 0xabcd_3344_5566_7788,
                ..facts(12, 8, 0xabcd, 0)
            },
            [0xbaef_0000_0000_0000, 0x0000_0800_0002_0080, 0, 0],
        ),
        (
            CycleFacts {
                next_pc: 0x1000,
                ..facts(13, 0x1000, 0, 0)
            },
            [0, 0x0000_1000_0000_0002, 0, 0],
        ),
        (
            CycleFacts {
                next_pc: 0x1030,
                ..facts(14, 1, 2, 0)
            },
            [0, 0x0000_2000_0001_0005, 0, 0],
        ),
    ]
}

// keep: (c) witness construction against hand-computed states
#[test]
fn hand_computed_cycles_and_words() {
    let layout = Layout::new(4, 4, 0).unwrap();
    let bytecode = program(&layout);
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    for (fact, expected) in cases() {
        let bits = builder.bits_row(&fact).unwrap();
        assert_eq!(bits, expected, "cycle {}", fact.bytecode_index);
        let row = &bytecode.rows()[fact.bytecode_index as usize];
        let base = BaseWords::from_facts(&fact);
        let z = LaneWitness::compute(&layout, row, &base, &bits);
        layout.check_one_hot(&bits).unwrap();
        assert_eq!(
            z.lane_values().check(),
            Ok(()),
            "cycle {}",
            fact.bytecode_index
        );
        let mut wrong = bits;
        wrong[0] ^= 1;
        let mut wrong_base = base;
        if row.variant.unwrap().is_store() {
            let reconstructed_post = fact.ram_pre_value ^ layout.inc(&wrong);
            assert_ne!(reconstructed_post, fact.ram_post_value);
        } else {
            wrong_base.rd_write_value = fact.rd_pre_value ^ layout.inc(&wrong);
        }
        assert!(!LaneWitness::compute(&layout, row, &wrong_base, &wrong)
            .lane_values()
            .holds());
    }
    let (load, bits) = cases()[11];
    let words = Words::compute(
        &layout,
        &bytecode.rows()[11],
        &BaseWords::from_facts(&load),
        &bits,
    );
    assert_eq!(words.add_sum, 11);
    assert_eq!(words.load_output, 0xffff_ffff_ffff_ff80);
    let (store, bits) = cases()[12];
    assert_eq!(
        Words::compute(
            &layout,
            &bytecode.rows()[12],
            &BaseWords::from_facts(&store),
            &bits
        )
        .store_inc,
        0xbaef_0000_0000_0000
    );
    let (add, bits) = cases()[0];
    let words = Words::compute(
        &layout,
        &bytecode.rows()[0],
        &BaseWords::from_facts(&add),
        &bits,
    );
    assert_eq!(
        (
            words.carry,
            words.carry_left,
            words.carry_right,
            words.carry_step
        ),
        (2, 3, 3, 3)
    );
}

// keep: (e) each constraint group rejects its witness mutation
#[test]
fn each_row_group_has_an_independent_failure_signal() {
    let layout = Layout::new(4, 4, 0).unwrap();
    let bytecode = program(&layout);
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    for (i, component) in [0, 0, 4, 0, 0, 0, 1, 2, 3, 4, 0].into_iter().enumerate() {
        let (mut fact, _) = cases()[i];
        match i {
            0 => fact.rd_post_value = 3,
            1 => fact.rd_post_value = 7,
            2 | 6 => fact.rd_post_value = 0,
            3 | 4 => fact.rd_post_value = 1,
            5 => fact.next_pc = 0x101c,
            7 => fact.ram_post_value = 0,
            8 => fact.next_pc = 0x1000,
            9 => fact.rd_post_value = 4,
            10 => fact.rd_post_value = 13,
            _ => unreachable!(),
        }
        let mut bits = builder.bits_row(&fact).unwrap();
        match i {
            3 | 9 => layout.write_pos(&mut bits, 2).unwrap(),
            4 => layout.write_pos(&mut bits, 0).unwrap(),
            5 => {
                layout.write_pos(&mut bits, 2).unwrap();
                set_bit(&mut bits, layout.keys_differ(), false);
                set_bit(&mut bits, layout.should_branch(), true);
            }
            10 => {
                layout.write_pos(&mut bits, 0).unwrap();
                set_bit(&mut bits, usize::from(layout.pos_ra()[0].start()) + 1, true);
                set_bit(&mut bits, usize::from(layout.pos_ra()[0].start()) + 2, true);
            }
            _ => {}
        }
        let row = &bytecode.rows()[i];
        let mut base = BaseWords::from_facts(&fact);
        if !row.variant.unwrap().is_store() {
            base.rd_write_value = fact.rd_pre_value ^ layout.inc(&bits);
        } else {
            assert_eq!(fact.ram_pre_value ^ layout.inc(&bits), fact.ram_post_value);
        }
        let values = LaneWitness::compute(&layout, row, &base, &bits).lane_values();
        assert_eq!(layout.check_one_hot(&bits).is_err(), i == 10);
        for (k, mask) in values.residual().into_iter().enumerate() {
            assert_eq!(
                mask != 0,
                i != 10 && k == component,
                "cycle {i}, component {k}"
            );
        }
    }
}

// keep: (e) witness generation reports the first malformed input
#[test]
fn fill_is_stateless_and_reports_first_error() {
    let layout = Layout::new(4, 4, 0).unwrap();
    let bytecode = program(&layout);
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    let facts: Vec<_> = cases().into_iter().map(|(fact, _)| fact).collect();
    let mut whole = [[u64::MAX; 4]; 15];
    builder.fill(&facts, &mut whole).unwrap();
    for split in 0..=facts.len() {
        let mut chunked = [[0; 4]; 15];
        let (left, right) = chunked.split_at_mut(split);
        builder.fill(&facts[..split], left).unwrap();
        builder.fill(&facts[split..], right).unwrap();
        assert_eq!(whole, chunked);
    }
    let mut untouched = [[17; 4]; 1];
    let error = builder.fill(&facts, &mut untouched).unwrap_err();
    assert_eq!(error.cycle, 1);
    assert_eq!(
        error.error,
        WitnessError::LengthMismatch { facts: 15, rows: 1 }
    );
    assert_eq!(untouched, [[17; 4]; 1]);
    let mut invalid = facts;
    invalid[3].bytecode_index = 16;
    let mut out = [[0; 4]; 15];
    assert_eq!(builder.fill(&invalid, &mut out).unwrap_err().cycle, 3);
    assert_eq!(&out[..3], &whole[..3]);
    assert_eq!(out[3], [0; 4]);
    assert!(matches!(
        builder.bits_row(&invalid[3]),
        Err(WitnessError::BytecodeIndexOutOfRange { bytecode_index: 16 })
    ));
    let instruction = decode_instruction(0x0000_0013, 0, false, RV64IMAC_JOLT).unwrap();
    let short = Bytecode::preprocess(&[instruction], &layout).unwrap();
    assert!(matches!(
        BitsBuilder::new(&layout, &short)
            .unwrap()
            .bits_row(&CycleFacts {
                bytecode_index: 1,
                ..CycleFacts::default()
            }),
        Err(WitnessError::InvalidRow { bytecode_index: 1 })
    ));
    let other = Layout::new(3, 4, 0).unwrap();
    assert!(matches!(
        BitsBuilder::new(&other, &bytecode),
        Err(WitnessError::LayoutMismatch)
    ));
    let shifted = Layout::new(4, 4, 8).unwrap();
    assert!(matches!(
        BitsBuilder::new(&shifted, &bytecode),
        Err(WitnessError::LayoutMismatch)
    ));
}

// keep: (e) witness generation rejects malformed accesses
#[test]
fn access_errors_and_ignored_facts_are_pinned() {
    let layout = Layout::new(4, 4, 0).unwrap();
    let bytecode = program(&layout);
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    let store = CycleFacts {
        rs2_value: 128,
        ..cases()[7].0
    };
    assert_eq!(
        builder.bits_row(&store),
        Err(WitnessError::AddressOutsideRam {
            relative_address: 128
        })
    );
    let store = CycleFacts {
        rs2_value: 9,
        ..cases()[7].0
    };
    assert_eq!(
        builder.bits_row(&store),
        Err(WitnessError::UnalignedAccess {
            relative_address: 9,
            width: 8
        })
    );
    let store = CycleFacts {
        ram_word_index: 2,
        ..cases()[7].0
    };
    assert_eq!(
        builder.bits_row(&store),
        Err(WitnessError::RamWordIndexMismatch {
            expected: 1,
            found: 2
        })
    );
    let (load, expected) = cases()[11];
    for post in [0, 1, u64::MAX] {
        assert_eq!(
            builder
                .bits_row(&CycleFacts {
                    ram_post_value: post,
                    ..load
                })
                .unwrap(),
            expected
        );
    }
    let fact = facts(0, 1, 1, 2);
    let bits = builder.bits_row(&fact).unwrap();
    let changed = CycleFacts {
        ram_word_index: u64::MAX,
        ram_pre_value: u64::MAX,
        ram_post_value: u64::MAX,
        next_pc: 19,
        ..fact
    };
    assert_eq!(builder.bits_row(&changed).unwrap(), bits);
    let original = BaseWords::from_facts(&fact);
    let changed = BaseWords {
        ram_read_value: u64::MAX,
        ..original
    };
    assert_eq!(
        LaneWitness::compute(&layout, &bytecode.rows()[0], &original, &bits),
        LaneWitness::compute(&layout, &bytecode.rows()[0], &changed, &bits)
    );
    let invalid = Words::compute(&layout, &Default::default(), &original, &[u64::MAX; 4]);
    assert_eq!(
        invalid,
        Words {
            control_residual: 1,
            ..Words::default()
        }
    );
}

// keep: (a) public witness and decoding APIs handle malformed inputs without panicking
#[test]
fn random_public_inputs_are_total() {
    let layout = Layout::new(4, 4, 0).unwrap();
    let bytecode = program(&layout);
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0x726f_7773);
    for &kind in Kind::ALL {
        let source = SourceInstruction::new(
            kind,
            SourceInstructionRow {
                address: rng.next_u64() as usize,
                operands: NormalizedOperands {
                    rs1: Some(rng.next_u32() as u8),
                    rs2: Some(rng.next_u32() as u8),
                    rd: Some(rng.next_u32() as u8),
                    imm: (u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64())) as i128,
                },
                inline: None,
                is_compressed: false,
            },
        );
        let _row = BytecodeRow::from_source(&source, rng.next_u64());
        let _preprocessed = Bytecode::preprocess(&[source], &layout);
    }
    for i in 0..4096 {
        let _random_layout = Layout::new(
            rng.next_u32() as usize,
            rng.next_u32() as usize,
            rng.next_u64(),
        );
        let _random_chunk = Chunk::new(rng.next_u32() as u16, rng.next_u32() as u8);
        let fact = CycleFacts {
            bytecode_index: if i % 2 == 0 {
                rng.next_u32()
            } else {
                rng.next_u32() % 16
            },
            rs1_value: rng.next_u64(),
            rs2_value: rng.next_u64(),
            rd_pre_value: rng.next_u64(),
            rd_post_value: rng.next_u64(),
            ram_word_index: rng.next_u64(),
            ram_pre_value: rng.next_u64(),
            ram_post_value: rng.next_u64(),
            next_pc: rng.next_u64(),
            ..CycleFacts::default()
        };
        let _result = builder.bits_row(&fact);
        let _fill_result = builder.fill(&[fact], &mut [[0; 4]]);
        let bits = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        let row = BytecodeRow {
            variant: bytecode.rows()[i % 16].variant,
            pc: rng.next_u64(),
            imm: rng.next_u64(),
            fall_through_pc: rng.next_u64(),
            pc_plus_imm: rng.next_u64(),
            rs1: rng.next_u32() as u8,
            rs2: rng.next_u32() as u8,
            rd: rng.next_u32() as u8,
            ..BytecodeRow::default()
        };
        let base = BaseWords::from_facts(&fact);
        let src = Sources::new(&layout, &row, &base, &bits);
        for source in Source::ALL {
            let _word = src.get(source);
        }
        let words = Words::compute(&layout, &row, &base, &bits);
        let _computed = LaneWitness::compute(&layout, &row, &base, &bits);
        let _assembled = LaneWitness::assemble(&words);
        let random = LaneWitness(std::array::from_fn(|_| rng.next_u64()));
        let _check_result = random.lane_values().check();
        assert_eq!(random.bit(usize::MAX), None);
        assert_eq!(random.lane_values().row(usize::MAX), None);
        for column in BytecodeColumn::ALL {
            let _column_value = row.column(column);
        }
        let _pc_index = bytecode.index_of_pc(rng.next_u64());
        let _final_index = bytecode.final_pc_index(rng.next_u64());
        for chunk in layout.chunks() {
            let _stored = chunk.stored(&bits);
            let _full = chunk.full(&bits);
            let _mask = chunk.digit_bit_mask(rng.next_u32() as u8);
            let _digit = chunk.digit_bit(&bits, rng.next_u32() as u8);
            let _write = chunk.write_digit(&mut [0; 4], rng.next_u32() as u8);
        }
        let _inc = layout.inc(&bits);
        let _bc = layout.bytecode_index(&bits);
        let _ram = layout.ram_index(&bits);
        let _pos = layout.pos(&bits);
        let _bc_write = layout.write_bytecode_index(&mut [0; 4], rng.next_u64());
        let _ram_write = layout.write_ram_index(&mut [0; 4], rng.next_u64());
        let _pos_write = layout.write_pos(&mut [0; 4], rng.next_u32() as u8);
        let pos = rng.next_u32() as u8;
        for kind in ShiftKind::ALL {
            if let Ok(form) = shift_form(kind, pos) {
                let _word = eval(form.terms(), &src);
            }
        }
        for kind in AccessKind::ALL {
            let _load = load_form(kind, pos);
            let _store = store_form(kind, pos);
        }
    }
}

// keep: (c) column zero carries LessThan
#[test]
fn canonical_witness_column_zero_is_less_than() {
    let layout = Layout::new(4, 4, 0).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0x4f_4e45);
    for variant in Variant::ALL.into_iter().map(Some).chain([None]) {
        for _ in 0..64 {
            let row = BytecodeRow {
                variant,
                pc: rng.next_u64(),
                imm: rng.next_u64(),
                fall_through_pc: rng.next_u64(),
                pc_plus_imm: rng.next_u64(),
                rs1: 0,
                rs2: 0,
                rd: 0,
                ..BytecodeRow::default()
            };
            let base = BaseWords {
                rs1_value: rng.next_u64(),
                rs2_value: rng.next_u64(),
                rd_write_value: rng.next_u64(),
                ram_read_value: rng.next_u64(),
                next_pc: rng.next_u64(),
                ..BaseWords::default()
            };
            let bits = std::array::from_fn(|_| rng.next_u64());
            assert_eq!(
                LaneWitness::compute(&layout, &row, &base, &bits).bit(0),
                Some(Words::compute(&layout, &row, &base, &bits).less_than != 0)
            );
        }
    }
}

// keep: (d) checked descriptors preserve wire semantics
#[test]
fn random_checked_descriptors_are_total_and_match_wire_definitions() {
    use crate::Term;
    let layout = Layout::new(4, 4, 0).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0x6465_7363);
    for i in 0..4096 {
        let row = BytecodeRow::default();
        let fact = facts(0, rng.next_u64(), rng.next_u64(), rng.next_u64());
        let bits = std::array::from_fn(|_| rng.next_u64());
        let sources = Sources::new(&layout, &row, &BaseWords::from_facts(&fact), &bits);
        let from = rng.next_u32() as u8;
        let to = rng.next_u32() as u8;
        let len = rng.next_u32() as u8;
        let fill = rng.next_u32() & 1 != 0;
        for source in Source::ALL {
            let term = if i % 2 == 0 {
                Term::new(source, from % 64, to % 64, 1, fill)
            } else {
                Term::new(source, from, to, len, fill)
            };
            if let Ok(term) = term {
                let expected = term.wires().fold(0, |value, wire| {
                    value ^ (((sources.get(wire.source) >> wire.bit) & 1) << wire.out)
                });
                assert_eq!(term.eval(&sources), expected);
                assert_eq!(
                    Term::new(
                        term.source(),
                        term.from(),
                        term.to(),
                        term.length(),
                        term.fill()
                    ),
                    Ok(term)
                );
            }
        }
    }
}

// keep: (e) configured traces reject mutated state bits
#[test]
fn addon_whole_traces_replay_and_reject_every_state_changing_bit() {
    use crate::Configuration;
    for configuration in Configuration::ALL {
        let layout = Layout::new_with_configuration(3, 6, 0x1000, configuration).unwrap();
        let mut rows = Vec::new();
        let mut facts = Vec::new();
        let mut registers = [0; 64];
        registers[3] = 0x55;
        let initial = registers;
        let ram = 0x1122_3344_5566_7788;
        let initial_ram = ram;
        for variant in configuration.variants().filter(|&v| v == Variant::ADVICE) {
            let index = rows.len();
            let pc = 0x100 + index as u64 * INSTRUCTION_BYTES;
            let rd = 3;
            let post = 0x00ab_cdef;
            let row = BytecodeRow {
                variant: Some(variant),
                pc,
                fall_through_pc: pc + 4,
                rd,
                ..BytecodeRow::default()
            };
            facts.push(CycleFacts {
                bytecode_index: index as u32,
                rs1_value: 0,
                rs2_value: registers[usize::from(row.rs2)],
                rd_pre_value: registers[usize::from(rd)],
                rd_post_value: post,
                ram_pre_value: ram,
                ram_post_value: ram,
                next_pc: pc + 4,
                ..CycleFacts::default()
            });
            registers[usize::from(rd)] = post;
            rows.push(row);
        }
        if rows.is_empty() {
            continue;
        }
        let bytecode = Bytecode::with_rows_for_test(rows, &layout);
        let mut committed = vec![[0; 4]; facts.len()];
        BitsBuilder::new(&layout, &bytecode)
            .unwrap()
            .fill(&facts, &mut committed)
            .unwrap();
        let replay = |committed: &[BitsRow]| {
            let mut state = initial;
            let mut memory = initial_ram;
            for (cycle, bits) in committed.iter().enumerate() {
                let row = bytecode.rows().get(layout.bytecode_index(bits) as usize)?;
                let variant = row.variant?;
                let next_pc = if let Some(next) = committed.get(cycle + 1) {
                    bytecode
                        .rows()
                        .get(layout.bytecode_index(next) as usize)?
                        .pc
                } else {
                    0x100 + facts.len() as u64 * INSTRUCTION_BYTES
                };
                if cycle == 0 && row.pc != 0x100 {
                    return None;
                }
                if layout.ram_index(bits) != 0 && variant.access().is_some() {
                    return None;
                }
                let base = BaseWords {
                    rs1_value: state[usize::from(row.rs1)],
                    rs2_value: state[usize::from(row.rs2)],
                    rd_write_value: state[usize::from(row.rd)]
                        ^ if variant.is_store() {
                            0
                        } else {
                            layout.inc(bits)
                        },
                    rd_pre_value: state[usize::from(row.rd)],
                    ram_read_value: memory,
                    next_pc,
                    ..BaseWords::default()
                };
                layout.check_one_hot(bits).ok()?;
                LaneWitness::compute(&layout, row, &base, bits)
                    .lane_values()
                    .check()
                    .ok()?;
                // Family links authenticate the values deliberately free in local rows.
                if variant == Variant::ADVICE && base.rd_write_value != 0x00ab_cdef {
                    return None;
                }
                if variant.is_store() {
                    memory ^= layout.inc(bits);
                } else if row.rd != 0 {
                    state[usize::from(row.rd)] = base.rd_write_value;
                }
            }
            Some((state, memory))
        };
        assert_eq!(
            replay(&committed),
            Some((registers, ram)),
            "{configuration}"
        );
        for cycle in 0..committed.len() {
            for bit in 0..256 {
                committed[cycle][bit / 64] ^= 1 << (bit % 64);
                if let Some(replayed) = replay(&committed) {
                    assert_eq!(
                        replayed,
                        (registers, ram),
                        "{configuration} cycle {cycle} bit {bit}"
                    );
                }
                committed[cycle][bit / 64] ^= 1 << (bit % 64);
            }
        }
    }
}

#[path = "cycle_tests/replay.rs"]
mod replay;
