//! M-extension guests and their expected results.
use binary_jolt_arith::{integer::MOpcode, Configuration};
use binary_jolt_prover::test_programs::asm;
use binary_jolt_verifier::program::ProgramMode;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{
    fixture::{binary_word, prepare_elf_with_scheme},
    fixture_admission, Prepared, RV64IM,
};

/// Signed and unsigned operands that reach the zero-divisor and overflow cases.
pub const OPERANDS: [(u64, u64); 5] = [
    ((-21i64) as u64, 3),
    (0xfedc_ba98_7654_3210, 0),
    (i64::MIN as u64, u64::MAX),
    (0x1234_5678_8000_0000, 0x7654_3210_ffff_ffff),
    (0x1234_5678_ffff_fff1, 0x9abc_def0_0000_0003),
];

const MULTILEVEL_RECORDS: u64 = 16_384;

/// `opcode rd, x2, x4`.
pub fn instruction(opcode: MOpcode, rd: u8) -> u32 {
    let (encoding, funct3) = match opcode {
        MOpcode::MUL => (0x33, 0),
        MOpcode::MULH => (0x33, 1),
        MOpcode::MULHSU => (0x33, 2),
        MOpcode::MULHU => (0x33, 3),
        MOpcode::DIV => (0x33, 4),
        MOpcode::DIVU => (0x33, 5),
        MOpcode::REM => (0x33, 6),
        MOpcode::REMU => (0x33, 7),
        MOpcode::MULW => (0x3b, 0),
        MOpcode::DIVW => (0x3b, 4),
        MOpcode::DIVUW => (0x3b, 5),
        MOpcode::REMW => (0x3b, 6),
        MOpcode::REMUW => (0x3b, 7),
    };
    binary_word(encoding, 1, funct3, rd, 2, 4)
}

pub fn immediate(words: &mut Vec<u32>, register: u8, value: u64) {
    let bytes = value.to_be_bytes();
    words.push(asm::addi(register, 0, i32::from(bytes[0])));
    for &byte in &bytes[1..] {
        words.extend([
            asm::slli(register, register, 8),
            asm::addi(register, register, i32::from(byte)),
        ]);
    }
}

/// Points `x20` at the program start and loads small operands into `x2` and `x4`.
pub fn operands(lhs: i32, rhs: i32) -> Vec<u32> {
    vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, lhs),
        asm::addi(4, 0, rhs),
    ]
}

/// [`operands`] for full words, with a cleared accumulator in `x11`.
pub fn prelude(lhs: u64, rhs: u64) -> Vec<u32> {
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8)];
    immediate(&mut words, 2, lhs);
    immediate(&mut words, 4, rhs);
    words.push(asm::addi(11, 0, 0));
    words
}

/// Stores register `output` as the public output and halts.
pub fn finish(words: &mut Vec<u32>, output: u8) {
    words.extend([asm::sd(20, output, -16), asm::jolt_success()]);
}

pub fn prepare(words: &[u32], configuration: Configuration, mode: ProgramMode) -> Prepared {
    prepare_elf_with_scheme(
        &build_elf64(words, &[], StrtabOrder::GnuLd),
        configuration,
        mode,
        &[],
        (),
        &fixture_admission(configuration, mode),
    )
}

/// One MUL record.
pub fn single_mul(mode: ProgramMode) -> Prepared {
    let mut words = operands(-21, 3);
    words.extend([instruction(MOpcode::MUL, 10), asm::jolt_success()]);
    prepare(&words, RV64IM, mode)
}

/// Runs `population` on fixed operands and outputs the sum of its results.
pub fn sum(population: &[(MOpcode, usize)], lhs: u64, rhs: u64, mode: ProgramMode) -> Prepared {
    let mut words = prelude(lhs, rhs);
    let mut expected = 0u64;
    for &(opcode, count) in population {
        for _ in 0..count {
            words.extend([instruction(opcode, 10), asm::add(11, 11, 10)]);
            expected = expected.wrapping_add(isa(opcode, lhs, rhs));
        }
    }
    finish(&mut words, 11);
    let prepared = prepare(&words, RV64IM, mode);
    assert_eq!(prepared.statement.device.outputs, expected.to_le_bytes());
    prepared
}

/// Enough DIV records for a schedule with nonterminal levels and an auxiliary root.
pub fn multilevel(mode: ProgramMode) -> Prepared {
    let (lhs, rhs) = ((-21i64) as u64, 3);
    let mut words = prelude(lhs, rhs);
    immediate(&mut words, 12, MULTILEVEL_RECORDS);
    words.extend([
        instruction(MOpcode::DIV, 0),
        instruction(MOpcode::DIV, 10),
        asm::add(11, 11, 10),
        asm::addi(12, 12, -1),
        asm::bne(12, 0, -12),
    ]);
    finish(&mut words, 11);
    let prepared = prepare(&words, RV64IM, mode);
    let counts = prepared.witness.integer_records().unwrap().counts();
    assert_eq!(counts[MOpcode::DIV as usize] as u64, MULTILEVEL_RECORDS);
    assert_eq!(counts.iter().sum::<usize>() as u64, MULTILEVEL_RECORDS);
    assert_eq!(
        prepared.statement.device.outputs,
        isa(MOpcode::DIV, lhs, rhs)
            .wrapping_mul(MULTILEVEL_RECORDS)
            .to_le_bytes()
    );
    prepared
}

fn sign_word(value: u32) -> u64 {
    i64::from(value as i32) as u64
}

// RISC-V M arithmetic uses wrapping products/division and sign-extends every W result.
pub fn isa(opcode: MOpcode, lhs: u64, rhs: u64) -> u64 {
    match opcode {
        MOpcode::MUL => lhs.wrapping_mul(rhs),
        MOpcode::MULH => ((i128::from(lhs as i64) * i128::from(rhs as i64)) >> 64) as u64,
        MOpcode::MULHSU => ((i128::from(lhs as i64) * i128::from(rhs)) >> 64) as u64,
        MOpcode::MULHU => ((u128::from(lhs) * u128::from(rhs)) >> 64) as u64,
        MOpcode::DIV => {
            if rhs == 0 {
                u64::MAX
            } else {
                (lhs as i64).wrapping_div(rhs as i64) as u64
            }
        }
        MOpcode::DIVU => lhs.checked_div(rhs).unwrap_or(u64::MAX),
        MOpcode::REM => {
            if rhs == 0 {
                lhs
            } else {
                (lhs as i64).wrapping_rem(rhs as i64) as u64
            }
        }
        MOpcode::REMU => {
            if rhs == 0 {
                lhs
            } else {
                lhs % rhs
            }
        }
        MOpcode::MULW => sign_word((lhs as u32).wrapping_mul(rhs as u32)),
        MOpcode::DIVW => sign_word(if rhs as u32 == 0 {
            u32::MAX
        } else {
            (lhs as i32).wrapping_div(rhs as i32) as u32
        }),
        MOpcode::DIVUW => sign_word((lhs as u32).checked_div(rhs as u32).unwrap_or(u32::MAX)),
        MOpcode::REMW => sign_word(if rhs as u32 == 0 {
            lhs as u32
        } else {
            (lhs as i32).wrapping_rem(rhs as i32) as u32
        }),
        MOpcode::REMUW => sign_word(if rhs as u32 == 0 {
            lhs as u32
        } else {
            (lhs as u32) % (rhs as u32)
        }),
    }
}
