//! Full-width records against the tracer's RV64M execution.

use super::*;
use crate::{Addon, Bytecode, Configuration, Layout};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;
use tracer::emulator::cpu::Cpu;
use tracer::emulator::terminal::DummyTerminal;
use tracer::instruction::Instruction;

/// The R-type word of `op rd, x1, x2` from the RISC-V unprivileged spec's M
/// encoding table: funct7 = 1, major opcode OP (0x33) or OP-32 (0x3b).
pub(super) fn instruction_word(op: MOpcode, rd: u32) -> u32 {
    let (major, funct3) = match op {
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
    1 << 25 | 2 << 20 | 1 << 15 | funct3 << 12 | rd << 7 | major
}

/// Executes `op rd, x1, x2` on the tracer and returns the destination
/// register after the write.
pub(super) fn execute(op: MOpcode, rd: u32, rs1: u64, rs2: u64) -> u64 {
    let instruction = Instruction::decode(instruction_word(op, rd), 0x8000_0000, false).unwrap();
    assert_eq!(instruction.source_instruction().kind(), op.source_kind());
    let mut cpu = Cpu::new(Box::new(DummyTerminal::default()));
    cpu.write_register(1, rs1 as i64);
    cpu.write_register(2, rs2 as i64);
    instruction.execute(&mut cpu);
    cpu.x[rd as usize] as u64
}

/// Signed and unsigned extremes at both widths, words whose low half is zero
/// or extreme under nonzero upper garbage, and seeded random words.
pub(super) fn operands() -> Vec<(u64, u64)> {
    let corners = [
        0,
        1,
        2,
        3,
        7,
        u64::MAX,
        u64::MAX - 1,
        i64::MIN as u64,
        i64::MAX as u64,
        i64::MIN as u64 + 1,
        0xffff_ffff,
        0x8000_0000,
        0x7fff_ffff,
        i32::MIN as i64 as u64,
        0x1_0000_0000,
        0xdead_beef_0000_0000,
        0x1234_5678_ffff_ffff,
        0xabcd_ef01_8000_0000,
        0x0000_0001_0000_0001,
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(0x6973_6176);
    let mut pairs: Vec<(u64, u64)> = corners
        .iter()
        .flat_map(|&a| corners.iter().map(move |&b| (a, b)))
        .collect();
    pairs.extend((0..512).map(|_| {
        let small = |rng: &mut ChaCha8Rng| rng.gen_range(-64i64..64) as u64;
        match rng.gen_range(0..3) {
            0 => (rng.gen(), rng.gen()),
            1 => (rng.gen(), small(&mut rng)),
            _ => (
                small(&mut rng),
                rng.gen::<u32>() as u64 >> rng.gen_range(0..32),
            ),
        }
    }));
    pairs
}

// keep: (c) integer record residuals against independent tracer outputs
#[test]
fn honest_records_match_the_tracer_and_zero_every_residual() {
    for op in MOpcode::ALL {
        let relation = Relation::<BigInt>::new(op.class());
        let w = op.width();
        for (rs1, rs2) in operands() {
            let record = op.encode(rs1, rs2);
            assert_eq!(
                record.rd,
                execute(op, 3, rs1, rs2),
                "{op:?} {rs1:#x} {rs2:#x}"
            );
            assert_eq!(
                w.truncate(record.advice),
                record.advice,
                "{op:?} advice width"
            );
            assert!(record.position < 64);
            assert!(
                relation
                    .residuals(&record)
                    .iter()
                    .all(|r| *r == BigInt::from(0)),
                "{op:?} {rs1:#x} {rs2:#x}"
            );
            assert!(relation.checks_hold(&record), "{op:?} {rs1:#x} {rs2:#x}");
            // z = [B = 0] on the low word, o = [a = -h, b = -1].
            let divides = !matches!(
                op.shape(),
                Shape::Mul | Shape::Mulhu | Shape::Mulh | Shape::Mulhsu
            );
            assert_eq!(
                record.zero_divisor,
                divides && w.truncate(rs2) == 0,
                "{op:?}"
            );
            let overflow = op.shape() == Shape::Div
                && w.truncate(rs2) == w.mask()
                && w.truncate(rs1) == 1 << w.sign_bit();
            assert_eq!(record.overflow, overflow, "{op:?}");
        }
    }
}

/// ISA corner values (RISC-V unprivileged spec, division table) for which the
/// tracer is the ground truth above; pinned here so a regression names the case.
// keep: (c) signed and unsigned division against RISC-V corner cases
#[test]
fn division_corner_cases_follow_the_isa_table() {
    let min = i64::MIN as u64;
    let neg_one = u64::MAX;
    let word_min = i32::MIN as i64 as u64;
    for (op, rs1, rs2, rd) in [
        (MOpcode::DIV, 9, 0, neg_one),
        (MOpcode::DIVU, 9, 0, u64::MAX),
        (MOpcode::REM, 9, 0, 9),
        (MOpcode::REMU, 9, 0, 9),
        (MOpcode::DIV, min, neg_one, min),
        (MOpcode::REM, min, neg_one, 0),
        (
            MOpcode::DIVW,
            0xffff_ffff_0000_0009,
            0x1234_0000_0000,
            neg_one,
        ),
        (MOpcode::DIVUW, 9, 0x5_0000_0000, u64::MAX),
        (
            MOpcode::REMW,
            0xffff_ffff_8000_0009,
            0x7_0000_0000,
            word_min + 9,
        ),
        (MOpcode::REMUW, 0x8000_0009, 0, word_min + 9),
        (MOpcode::DIVW, word_min, neg_one, word_min),
        (MOpcode::REMW, word_min, neg_one, 0),
        (
            MOpcode::MULW,
            0x1_0000_0003,
            0xffff_0000_7fff_ffff,
            0x7fff_fffd,
        ),
    ] {
        assert_eq!(op.encode(rs1, rs2).rd, rd, "{op:?} {rs1:#x} {rs2:#x}");
        assert_eq!(
            execute(op, 3, rs1, rs2),
            rd,
            "tracer {op:?} {rs1:#x} {rs2:#x}"
        );
    }
}

/// A destination of x0 discards the result: the tracer leaves x0 at zero and
/// lowering gives the row no mode, so no class claims a record for it.
// keep: (a) writes to x0 omit integer records
#[test]
fn discarded_destinations_have_no_record() {
    let layout =
        Layout::new_with_configuration(1, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    for op in MOpcode::ALL {
        assert_eq!(execute(op, 0, 7, 3), 0, "{op:?}");
        for rd in [0, 3] {
            let source =
                decode_instruction(instruction_word(op, rd), 0x100, false, RV64IMAC_JOLT).unwrap();
            let code = Bytecode::preprocess(std::slice::from_ref(&source), &layout).unwrap();
            let class = code.rows()[0].mode.and_then(MOpcode::from_mode);
            assert_eq!(class, (rd != 0).then_some(op), "{op:?} rd = x{rd}");
        }
    }
}

/// A wrong output fails some row or check under the honest hints. Each pair
/// flips output bits 0, 1, the sign bit and one random bit.
// keep: (e) full-width integer rows reject wrong outputs
#[test]
fn wrong_outputs_are_rejected() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x7772_6f6e);
    for op in MOpcode::ALL {
        let relation = Relation::<BigInt>::new(op.class());
        let w = op.width();
        for (rs1, rs2) in operands().into_iter().step_by(7) {
            let honest = op.encode(rs1, rs2);
            for bit in [0, 1, w.sign_bit(), rng.gen_range(0..w.bits())] {
                let mut record = honest;
                record.rd = w.signed(honest.rd ^ 1 << bit) as u64;
                assert!(
                    !relation.accepts(&record),
                    "{op:?} {rs1:#x} {rs2:#x} bit {bit}"
                );
            }
        }
    }
}

/// Word outputs: the equations read only the low word, so a wrong upper half
/// is caught by the sign-extension check alone.
// keep: (e) word outputs reject invalid sign extension
#[test]
fn word_outputs_need_their_sign_extension_check() {
    for op in MOpcode::ALL
        .into_iter()
        .filter(|op| op.width() == Width::WORD)
    {
        let relation = Relation::<BigInt>::new(op.class());
        for (rs1, rs2) in operands().into_iter().step_by(11) {
            let mut record = op.encode(rs1, rs2);
            record.rd ^= 1 << 47;
            assert!(relation.rows_hold(&record), "{op:?}");
            assert!(!relation.checks_hold(&record), "{op:?}");
        }
    }
}

/// With any native position `k < 64` and
/// any advice word, a wrong signed remainder fails some row. The adversary
/// tries the honest advice, a random word, and the packing that would satisfy
/// the main and gap rows if one existed.
// keep: (e) full-width remainder rows reject wrong outputs at each split
#[test]
fn signed_remainder_rejects_wrong_outputs_at_every_split() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x7370_6c74);
    for op in [MOpcode::REM, MOpcode::REMW] {
        let relation = Relation::<BigInt>::new(op.class());
        let w = op.width();
        for (rs1, rs2) in operands().into_iter().step_by(5) {
            let honest = op.encode(rs1, rs2);
            let (u, v) = (w.signed(rs1).unsigned_abs(), w.signed(rs2).unsigned_abs());
            let wrong = [
                honest.rd ^ 1,
                w.signed(honest.rd.wrapping_add(rs2)) as u64,
                w.signed(rng.gen()) as u64,
            ];
            for rd in wrong.into_iter().filter(|&rd| rd != honest.rd) {
                let t = w.signed(rd).unsigned_abs();
                for position in 0..64u8 {
                    let mut advice = vec![honest.advice, w.truncate(rng.gen())];
                    let shift = u32::from(position);
                    if let (Some(q), Some(gap)) = (
                        u.checked_sub(t).and_then(|n| n.checked_div(v)),
                        v.checked_sub(t + 1),
                    ) {
                        if shift < w.bits() && gap >> shift == 0 {
                            advice.push(w.truncate(gap | q.checked_shl(shift).unwrap_or(0)));
                        }
                    }
                    for advice in advice {
                        for zero_divisor in [false, true] {
                            let record = Record {
                                rd,
                                advice,
                                position,
                                zero_divisor,
                                ..honest
                            };
                            assert!(
                                !relation.rows_hold(&record),
                                "{op:?} {rs1:#x} {rs2:#x} k={position}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// REMW positions `32 <= k < 64` decode to
/// `Q = G = 0`. The rows then force `T = U` and, for `B != 0`, `|a| = |b| - 1`,
/// so they accept exactly the ISA remainder `r = a` and only on such inputs.
// keep: (c) word remainder decoding above the signed-word position range
#[test]
fn remw_high_positions_decode_to_zero() {
    let relation = Relation::<BigInt>::new(MOpcode::REMW.class());
    let w = Width::WORD;
    let mut rng = ChaCha8Rng::seed_from_u64(0x6b33_3200);
    for position in 32..64u8 {
        let advice = w.truncate(rng.gen());
        let record = Record {
            advice,
            position,
            ..Record::default()
        };
        assert_eq!(MOpcode::REMW.class().view_values(&record)[3..], [0, 0]);
        for (rs1, rs2, accepted) in [
            (5u64, 6u64, true),
            (-5i64 as u64, 6, true),
            (5, -6i64 as u64, true),
            (0x7fff_ffff, i32::MIN as i64 as u64, true),
            (7, 0, true),
            (7, 3, false),
            (0, 5, false),
        ] {
            let honest = MOpcode::REMW.encode(rs1, rs2);
            assert_eq!(honest.rd, execute(MOpcode::REMW, 3, rs1, rs2));
            let record = Record {
                advice,
                position,
                ..honest
            };
            assert_eq!(
                relation.accepts(&record),
                accepted,
                "{rs1:#x} {rs2:#x} k={position}"
            );
            let wrong = Record {
                rd: w.signed(honest.rd ^ 4) as u64,
                ..record
            };
            assert!(!relation.accepts(&wrong), "{rs1:#x} {rs2:#x} k={position}");
        }
    }
}
