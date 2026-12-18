//! Committed-program weights against decoded rows and Boolean bit tables.

use super::*;
use binary_jolt_arith::{Addon, BytecodeRow};
use jolt_protocol_traits::claims::SumcheckChallenges;
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
};

type Seed = RecordedTranscript;

fn points(seed: &mut Seed) -> BytecodeReadPoints<F128> {
    BytecodeReadPoints::new(
        &seed.challenge_vector(17).unwrap(),
        seed.challenge_vector(5).unwrap(),
        seed.challenge_vector(8).unwrap(),
        seed.challenge_vector(8).unwrap(),
        seed.challenge_vector(8).unwrap(),
    )
    .unwrap()
}

fn coefficients(seed: &mut Seed) -> BytecodeReadAddressChallenges<F128> {
    BytecodeReadAddressChallenges::from_transcript_values(std::iter::from_fn(|| {
        Some(seed.challenge().unwrap())
    }))
    .unwrap()
}

fn row_weights(
    configuration: Configuration,
    row: &BytecodeRow,
    pc: u64,
    p: &BytecodeReadPoints<F128>,
    c: &BytecodeReadAddressChallenges<F128>,
) -> [F128; 5] {
    let values = functions(configuration, row, pc, p);
    let coefficients = [
        c.imm,
        c.fall_through_pc,
        c.pc_plus_imm,
        c.pc,
        c.variant,
        c.shift_kind,
        c.access_kind,
        c.key_kind,
        c.branch,
        c.rs1_ra,
        c.rs2_ra,
        c.rd_wa_read,
        c.rd_wa_write,
        c.store,
        c.entry,
        c.next,
    ];
    [
        (0..9).map(|i| coefficients[i] * values[i]).sum(),
        (9..12).map(|i| coefficients[i] * values[i]).sum(),
        (12..14).map(|i| coefficients[i] * values[i]).sum(),
        coefficients[14] * values[14],
        coefficients[15] * values[15],
    ]
}

fn bytecode(seed: &mut Seed, lowest_address: u64, log_K: usize) -> Bytecode {
    let kinds = [
        Kind::ADD,
        Kind::ADDI,
        Kind::SLT,
        Kind::SLTI,
        Kind::SLTU,
        Kind::SLTIU,
        Kind::SLLI,
        Kind::SRLI,
        Kind::SRAI,
        Kind::SLLIW,
        Kind::SRLIW,
        Kind::SRAIW,
        Kind::LB,
        Kind::LH,
        Kind::LW,
        Kind::LD,
        Kind::LBU,
        Kind::LHU,
        Kind::LWU,
        Kind::SB,
        Kind::SH,
        Kind::SW,
        Kind::SD,
        Kind::BEQ,
        Kind::BNE,
        Kind::BLT,
        Kind::BGEU,
        Kind::JAL,
        Kind::JALR,
        Kind::LUI,
        Kind::AUIPC,
        Kind::ECALL,
        Kind::EBREAK,
    ];
    let program = (0..48)
        .filter(|slot| slot % 7 != 3)
        .enumerate()
        .map(|(index, slot)| {
            let kind = kinds[index % kinds.len()];
            let draw: F128 = seed.challenge().unwrap();
            let random = draw.to_raw() as u64;
            let signed = (random & 4095) as i128 - 2048;
            let imm = match kind {
                Kind::ADD | Kind::SLT | Kind::SLTU | Kind::ECALL => 0,
                Kind::EBREAK => 1,
                Kind::SLLI | Kind::SRLI => i128::from(random & 63),
                Kind::SRAI => i128::from(0x400 | (random & 63)),
                Kind::SLLIW | Kind::SRLIW => i128::from(random & 31),
                Kind::SRAIW => i128::from(0x400 | (random & 31)),
                Kind::LUI | Kind::AUIPC => i128::from((random as i32) & !4095),
                Kind::BEQ | Kind::BNE | Kind::BLT | Kind::BGEU | Kind::JAL => signed & !1,
                _ => signed,
            };
            SourceInstruction::new(
                kind,
                SourceInstructionRow {
                    address: (1_usize << 32) - 128 + 4 * slot,
                    operands: NormalizedOperands {
                        rs1: Some((random >> 12 & 31) as u8),
                        rs2: Some((random >> 17 & 31) as u8),
                        rd: Some(if index % 4 == 0 {
                            0
                        } else {
                            (random >> 22 & 31) as u8
                        }),
                        imm,
                    },
                    inline: None,
                    is_compressed: false,
                },
            )
        })
        .collect::<Vec<_>>();
    Bytecode::preprocess(&program, &Layout::new(log_K, 8, lowest_address).unwrap()).unwrap()
}

fn assert_column_weights(seed: &mut Seed, bytecode: &Bytecode) {
    let p = points(seed);
    let c = coefficients(seed);
    let a_bc = seed.challenge_vector(bytecode.log_K()).unwrap();
    let mut expected = [F128::zero(); 5];
    for (index, row) in bytecode.rows().iter().enumerate() {
        let equality = eq_index(&a_bc, index).unwrap();
        let pc = bytecode.pc_base() + 4 * index as u64;
        for (sum, value) in
            expected
                .iter_mut()
                .zip(row_weights(bytecode.configuration(), row, pc, &p, &c))
        {
            *sum += equality * value;
        }
    }
    assert_eq!(
        column_weights(&BytecodeWeights::new(&p, &c).unwrap(), bytecode, &a_bc),
        expected,
        "lowest_address={:#x}",
        bytecode.lowest_address()
    );
}

// keep: (c) weights read from packed columns equal the sums over decoded rows
#[test]
fn bytecode_weights_from_columns_match_sums_over_rows() {
    let mut seed = recorded_fixture(b"committed-bytecode-weights-3a");
    for lowest_address in [0, 2048, (1_u64 << 32) + 8, u64::MAX - (1 << 22) + 1] {
        let bytecode = bytecode(&mut seed, lowest_address, 6);
        for _ in 0..3 {
            assert_column_weights(&mut seed, &bytecode);
        }
    }
    run_in_pool(2, || {
        let bytecode = bytecode(&mut seed, 2048, 13);
        assert_column_weights(&mut seed, &bytecode);
    });
}

// keep: (c) the PC geometry is the multilinear extension of each PC bit
#[test]
fn geometry_is_a_multilinear_extension_of_each_pc_and_fallthrough_bit() {
    let mut seed = recorded_fixture(b"committed-bytecode-geometry-3a");
    for b in 1..=8 {
        for pc_base in [0, 4, u64::MAX - (4_u64 << b) + 1] {
            for _ in 0..2 {
                let a_bc = seed.challenge_vector(b).unwrap();
                let isolated = (0..4)
                    .map(|index| {
                        let mut c = BytecodeReadAddressChallenges::from_transcript_values(
                            std::iter::repeat(F128::zero()),
                        )
                        .unwrap();
                        match index {
                            0 => c.pc = F128::one(),
                            1 => c.fall_through_pc = F128::one(),
                            2 => c.entry = F128::one(),
                            _ => c.next = F128::one(),
                        }
                        c
                    })
                    .collect::<Vec<_>>();
                let mut p = points(&mut seed);
                for bit in 0..64 {
                    p.r_bit = (0..6)
                        .map(|coordinate| {
                            if bit >> coordinate & 1 == 0 {
                                F128::zero()
                            } else {
                                F128::one()
                            }
                        })
                        .collect();
                    let expected = [0, 4].map(|offset| {
                        let table = (0..1_usize << b)
                            .map(|index| {
                                let word = (pc_base + 4 * index as u64).wrapping_add(offset);
                                F128::from_u64(word >> bit & 1)
                            })
                            .collect();
                        evaluate(table, &a_bc)
                    });
                    for (index, c) in isolated.iter().enumerate() {
                        let mut expected_weights = [F128::zero(); 5];
                        let (slot, value) = match index {
                            0 => (0, expected[0]),
                            1 => (0, expected[1]),
                            2 => (3, expected[0]),
                            _ => (4, expected[0]),
                        };
                        expected_weights[slot] = value;
                        assert_eq!(
                            BytecodeWeights::new(&p, c)
                                .unwrap()
                                .from_columns(&[F128::zero(); 256], &Codec::new(0, pc_base), &a_bc)
                                .unwrap(),
                            expected_weights,
                            "b={b} pc_base={pc_base:#x} bit={bit} coefficient={index}"
                        );
                    }
                }
            }
        }
    }
}

// keep: (c) the expansion offset against every Boolean row table
#[test]
fn expansion_geometry_matches_every_boolean_row_table() {
    let mut seed = recorded_fixture(b"aperture-geometry-d2");
    let config = Configuration::RV64I.with(Addon::Xgf128);
    for b in 1..=8 {
        for extent in 0..=1_u64 << b {
            for pc_base in [0, 4, u64::MAX - (4_u64 << b) + 1] {
                let address = seed.challenge_vector(b).unwrap();
                let p = points(&mut seed);
                let c = coefficients(&mut seed);
                let weights = BytecodeWeights::new(&p, &c).unwrap();
                let bit_weights = (0..64)
                    .map(|bit| eq_index(&p.r_bit, bit).unwrap())
                    .collect::<Vec<_>>();
                let expected = [0, 4].map(|offset| {
                    let table = (0..1_u64 << b)
                        .map(|index| {
                            let word = (pc_base + 4 * index).wrapping_add(offset)
                                + u64::from(index >= extent);
                            bit_weights.iter().enumerate().fold(
                                F128::zero(),
                                |sum, (bit, weight)| {
                                    sum + *weight * F128::from_u64(word >> bit & 1)
                                },
                            )
                        })
                        .collect();
                    evaluate(table, &address)
                });
                assert_eq!(
                    weights.geometry(pc_base, &address, config, extent).unwrap(),
                    expected,
                    "b={b} extent={extent} base={pc_base}"
                );
            }
        }
    }
}

// keep: (a) invalid dimensions and bases are typed errors
#[test]
fn expansion_geometry_rejects_invalid_dimensions_and_base() {
    let mut seed = recorded_fixture(b"aperture-geometry-boundaries-d2");
    let p = points(&mut seed);
    let c = coefficients(&mut seed);
    let weights = BytecodeWeights::new(&p, &c).unwrap();
    for b in [0, Configuration::ALL_ON.max_log_bytecode() + 1, 128] {
        assert!(weights
            .geometry(0, &vec![F128::zero(); b], Configuration::ALL_ON, 0)
            .is_err());
    }
    assert!(weights
        .geometry(u64::MAX - 3, &[F128::zero()], Configuration::RV64I, 1)
        .is_err());
    assert!(weights
        .geometry(0, &[F128::zero()], Configuration::RV64I, 3)
        .is_err());
}
