#![expect(
    clippy::unwrap_used,
    reason = "acceptance fixtures require valid source rows and codec outputs"
)]

use std::ops::Range;

use binary_jolt_arith::lanes::{LaneLayout, PC_PLUS_IMM_HIGH, PC_PLUS_IMM_LOW};
use binary_jolt_arith::{
    lanes, Addon, BitsRow, BytecodeColumn, BytecodeRow, Codec, CodecError, Configuration, Layout,
    Variant, INSTRUCTION_BYTES, STATIC_LANES,
};
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
};

use super::common::{fixtures::FIXTURES, harness};

fn bit(bits: &BitsRow, lane: usize) -> u64 {
    (bits[lane / 64] >> (lane % 64)) & 1
}

fn word(bits: &BitsRow, lanes: Range<usize>) -> u64 {
    lanes
        .enumerate()
        .fold(0, |value, (shift, lane)| value | (bit(bits, lane) << shift))
}

/// Clears the `PCPlusImm` of a `from_source` row that no relation reads, as
/// lowering does.
fn canonical(mut row: BytecodeRow) -> BytecodeRow {
    row.canonicalize_pc_plus_imm(Configuration::RV64I);
    row
}

fn reconstructed(bits: &BitsRow, upper: (u32, u32), pc_base: u64) -> [(BytecodeColumn, u64); 7] {
    let variant = word(bits, lanes::VARIANT);
    let valid = u64::from(variant.count_ones() % 2);
    // Flag d stands for the high word H - 1 + d, no flag for H - 1.
    let below = ((pc_base >> 32) as u32).wrapping_sub(1);
    let pc_high = (1..4)
        .zip(PC_PLUS_IMM_HIGH)
        .filter(|&(_, lane)| bit(bits, lane) == 1)
        .fold(u32::from(valid == 1) * below, |high, (d, _)| {
            high ^ below ^ below.wrapping_add(d)
        });
    let access = Configuration::RV64I
        .variants()
        .filter(|v| v.access().is_some())
        .fold(0, |sum, v| {
            sum ^ bit(bits, lanes::VARIANT.start + v.index())
        });
    let high = (u64::from(upper.0) & 0_u64.wrapping_sub(access))
        ^ (u64::from(upper.0 ^ upper.1) & 0_u64.wrapping_sub(bit(bits, lanes::MEM_UPPER_WRAP)))
        ^ (u64::from(u32::MAX) & 0_u64.wrapping_sub(bit(bits, lanes::SIGN_NONMEM)));
    let register = |base| {
        let nonzero = word(bits, base..base + 31);
        (nonzero << 1) | (valid ^ u64::from(nonzero.count_ones() % 2))
    };
    [
        (BytecodeColumn::Valid, valid),
        (BytecodeColumn::Variant, variant),
        (
            BytecodeColumn::Imm,
            word(bits, lanes::IMM_LOW) | (high << 32),
        ),
        (
            BytecodeColumn::PCPlusImm,
            word(bits, PC_PLUS_IMM_LOW) | (u64::from(pc_high) << 32),
        ),
        (BytecodeColumn::Rs1Ra, register(lanes::RS1)),
        (BytecodeColumn::Rs2Ra, register(lanes::RS2)),
        (BytecodeColumn::RdWa, register(lanes::RD)),
    ]
}

// keep: (e) codec rejects forged immediates in the static wire
#[test]
fn literal_rows_pin_static_wire_lanes() {
    assert_eq!(STATIC_LANES, 207);
    // Wire rows exercise each register family independently of decoded operand shapes.
    for (row, expected) in [
        (
            BytecodeRow {
                variant: Some(Variant::ADD),
                pc: 0,
                imm: 0xffff_ffff_89ab_cdef,
                fall_through_pc: 4,
                pc_plus_imm: 0,
                rs1: 3,
                rs2: 17,
                rd: 29,
                ..BytecodeRow::default()
            },
            [
                0x0000_8000_0000_0001,
                0x0000_0000_1000_0000,
                0x0000_0626_af37_bc80,
                0x0000_0000_0000_1000,
            ],
        ),
        (
            BytecodeRow {
                variant: Some(Variant::LB),
                pc: 0,
                imm: 0x1234_5678,
                fall_through_pc: 4,
                pc_plus_imm: 0xffff_ffff_89ab_cdef,
                rs1: 5,
                rs2: 13,
                rd: 27,
                ..BytecodeRow::default()
            },
            [
                0x0002_0000_0000_8000,
                0x0000_0000_0100_0000,
                0xbcde_f848_d159_e020,
                0x0000_0000_0000_089a,
            ],
        ),
    ] {
        let codec = Codec::new(0, 0);
        for (column, value) in reconstructed(&expected, codec.upper_words(), 0) {
            assert_eq!(value, row.column(column));
        }
        if row.variant == Some(Variant::LB) {
            // Keep the frozen lane vector, but its raw immediate is outside the ISA interval.
            assert_eq!(codec.encode(&row), Err(CodecError::AccessUpperWord));
        } else {
            assert_eq!(codec.encode(&row), Ok(expected));
        }
    }
}

// keep: (d) dense wire lanes reconstruct padded bytecode rows
#[test]
fn corpus_lanes_reconstruct_every_padded_row_with_dense_geometry() {
    let mut seen = [false; 44];
    let corpus = FIXTURES
        .iter()
        .flat_map(|fixture| fixture.words)
        .copied()
        .collect::<Vec<_>>();
    for lowest in [0, (1_u64 << 31) - (1 << 16), u64::MAX - (1 << 22) + 1] {
        let layout = Layout::new(7, 1, lowest).unwrap();
        for base in [4, (1_u64 << 32) - 4, u64::MAX - 511] {
            let codec = Codec::new(lowest, base);
            let program = corpus
                .iter()
                .enumerate()
                .map(|(i, &instruction)| {
                    let offset = if base == u64::MAX - 511 && i + 1 == corpus.len() {
                        508
                    } else {
                        8 * i as u64
                    };
                    (base + offset, instruction)
                })
                .collect::<Vec<_>>();
            let bytecode = harness::bytecode(&program, &layout);
            assert_eq!(bytecode.pc_base(), base);
            assert_eq!(
                bytecode.extent(),
                if base == u64::MAX - 511 {
                    128
                } else {
                    2 * corpus.len() as u64 - 1
                }
            );
            for (index, row) in bytecode.rows().iter().enumerate() {
                let bits = codec.encode(row).unwrap();
                for (column, value) in reconstructed(&bits, codec.upper_words(), base) {
                    assert_eq!(
                        value,
                        row.column(column),
                        "{lowest:#x} {base:#x} {index} {column:?}"
                    );
                }
                assert_eq!(word(&bits, STATIC_LANES..256), 0);
                if let Some(variant) = row.variant {
                    seen[variant.index()] = true;
                    assert_eq!(row.column(BytecodeColumn::PC), base + 4 * index as u64);
                    assert_eq!(
                        row.column(BytecodeColumn::FallThroughPC),
                        (base + 4 * index as u64).wrapping_add(INSTRUCTION_BYTES)
                    );
                } else {
                    assert_eq!(bits, [0; 4]);
                }
            }
        }
        let invalid = BytecodeRow {
            variant: None,
            pc: u64::MAX,
            imm: 0x1234_5678_9abc_def0,
            fall_through_pc: u64::MAX,
            pc_plus_imm: u64::MAX,
            rs1: 31,
            rs2: 31,
            rd: 31,
            ..BytecodeRow::default()
        };
        assert_eq!(Codec::new(lowest, 0).encode(&invalid), Ok([0; 4]));
    }
    assert!(seen.into_iter().all(|present| present));
}

fn source(kind: Kind, immediate: i128) -> SourceInstruction {
    SourceInstruction::new(
        kind,
        SourceInstructionRow {
            address: 4,
            operands: NormalizedOperands {
                rs1: Some(0),
                rs2: Some(0),
                rd: Some(1),
                imm: immediate,
            },
            inline: None,
            is_compressed: false,
        },
    )
}

// keep: (b) reserved upper words admitted out-of-range immediates
#[test]
fn access_interval_upper_words_exhaust_signed_twelve_bits() {
    let rv64i = Configuration::RV64I;
    for (configuration, (lowest, upper)) in [rv64i, rv64i.with(Addon::Xkeccak)]
        .into_iter()
        .flat_map(|configuration| {
            [
                (0, (0xffff_ffff, 0)),
                (1, (0xffff_ffff, 0)),
                (2048, (0xffff_ffff, 0)),
                ((1_u64 << 31) - (1 << 16), (0xffff_ffff, 0)),
                ((1_u64 << 32) - 8, (0xffff_fffe, 0xffff_ffff)),
                ((1_u64 << 32) - 1, (0xffff_fffe, 0xffff_ffff)),
                (1_u64 << 32, (0xffff_fffe, 0xffff_ffff)),
                ((1_u64 << 32) + 8, (0xffff_fffe, 0xffff_ffff)),
                ((1_u64 << 32) + 17, (0xffff_fffe, 0xffff_ffff)),
                (u64::MAX - (1 << 22) + 1, (0, 1)),
                (u64::MAX - 31, (0xffff_ffff, 0)),
            ]
            .map(|interval| (configuration, interval))
        })
    {
        let codec = Codec::for_configuration(configuration, lowest, 0);
        let lanes = LaneLayout::new(configuration);
        assert_eq!(codec.upper_words(), upper);
        for kind in [Kind::LB, Kind::SB, Kind::LD, Kind::SD] {
            let context = format!("{configuration} {lowest:#x} {kind:?}");
            let mut wraps = 0;
            for raw in -2048_i128..=2047 {
                let row = canonical(BytecodeRow::from_source(&source(kind, raw), lowest).unwrap());
                let bits = codec.encode(&row).unwrap();
                let expected = (raw as u64).wrapping_sub(lowest);
                assert_eq!(row.imm, expected);
                let wrap = bit(&bits, lanes.mem_upper_wrap);
                assert_eq!(
                    wrap,
                    u64::from((expected >> 32) as u32 == upper.1),
                    "{context} {raw}"
                );
                wraps += wrap;
                assert_eq!(bit(&bits, lanes.sign_nonmem), 0);
                let high = if wrap == 1 { upper.1 } else { upper.0 };
                assert_eq!(
                    word(&bits, lanes.imm_low.clone()) | u64::from(high) << 32,
                    expected,
                    "{context} {raw}"
                );
            }
            if matches!(lowest, 0 | 0xffff_fff8 | 0x1_0000_0000 | 0x1_0000_0008) {
                assert!((1..4096).contains(&wraps), "{context}: {wraps}");
            }
            let row = canonical(BytecodeRow::from_source(&source(kind, 0), lowest).unwrap());
            let unread = u64::from(upper.1.wrapping_add(1)) << 32;
            for imm in [
                (-2049_i64 as u64).wrapping_sub(lowest),
                2048_u64.wrapping_sub(lowest),
                unread,
                unread | 0x7b,
            ] {
                assert_eq!(
                    codec.encode(&BytecodeRow { imm, ..row }),
                    Err(CodecError::AccessUpperWord),
                    "{context} {imm:#x}"
                );
            }
        }
    }
}

// keep: (e) codec rejects forged nonaccess immediate shapes
#[test]
fn every_nonaccess_shape_boundary_is_sign_extended_and_forgery_rejected() {
    let codec = Codec::new(0, 0);
    for (kinds, bounds) in [
        (&[Kind::ADD][..], &[0_i128][..]),
        (
            &[
                Kind::ADDI,
                Kind::ADDIW,
                Kind::ANDI,
                Kind::ORI,
                Kind::XORI,
                Kind::SLTI,
                Kind::SLTIU,
                Kind::JALR,
            ],
            &[-2048, 2047],
        ),
        (
            &[
                Kind::BEQ,
                Kind::BNE,
                Kind::BLT,
                Kind::BGE,
                Kind::BLTU,
                Kind::BGEU,
            ],
            &[-4096, 4094],
        ),
        (&[Kind::JAL], &[-1_048_576, 1_048_574]),
        (&[Kind::LUI, Kind::AUIPC], &[-2_147_483_648, 2_147_479_552]),
        (&[Kind::SLLI, Kind::SRLI], &[0, 63]),
        (&[Kind::SLLIW, Kind::SRLIW], &[0, 31]),
        (&[Kind::SRAI], &[0x400, 0x43f]),
        (&[Kind::SRAIW], &[0x400, 0x41f]),
        (&[Kind::FENCE, Kind::ECALL], &[0]),
        (&[Kind::EBREAK], &[1]),
    ] {
        for &kind in kinds {
            for &immediate in bounds {
                let row = canonical(BytecodeRow::from_source(&source(kind, immediate), 0).unwrap());
                let expected_high = if row.imm & (1 << 31) == 0 {
                    0
                } else {
                    u32::MAX
                };
                assert_eq!(
                    (row.imm >> 32) as u32,
                    expected_high,
                    "{kind:?} {immediate}"
                );
                let bits = codec.encode(&row).unwrap();
                assert_eq!(bit(&bits, lanes::SIGN_NONMEM), (row.imm >> 31) & 1);
                assert_eq!(bit(&bits, lanes::MEM_UPPER_WRAP), 0);
                for (column, value) in reconstructed(&bits, codec.upper_words(), 0) {
                    assert_eq!(value, row.column(column), "{kind:?} {immediate} {column:?}");
                }
                let malformed = BytecodeRow {
                    imm: row.imm ^ (1_u64 << 63),
                    ..row
                };
                assert_eq!(codec.encode(&malformed), Err(CodecError::NonSignExtended));
            }
        }
    }
}
