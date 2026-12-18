use super::*;

// keep: (e) source decoder rejects malformed operand shapes and immediates just past each ISA range
#[test]
fn malformed_source_shape_and_immediate_domains() {
    let row = |kind, operands| {
        SourceInstruction::new(
            kind,
            SourceInstructionRow {
                address: 4,
                operands,
                inline: None,
                is_compressed: false,
            },
        )
    };
    let base = NormalizedOperands {
        rs1: Some(1),
        rs2: Some(2),
        rd: Some(3),
        imm: 0,
    };
    for (operands, operand) in [
        (NormalizedOperands { rs1: None, ..base }, "rs1"),
        (NormalizedOperands { rs2: None, ..base }, "rs2"),
        (NormalizedOperands { rd: None, ..base }, "rd"),
    ] {
        assert_eq!(
            BytecodeRow::from_source(&row(Kind::ADD, operands), 0),
            Err(BytecodeRowError::MissingOperand {
                kind: Kind::ADD,
                operand
            })
        );
    }
    let bad = row(
        Kind::ADD,
        NormalizedOperands {
            rd: Some(32),
            ..base
        },
    );
    let error = BytecodeRowError::RegisterOutOfRange { register: 32 };
    assert_eq!(BytecodeRow::from_source(&bad, 0), Err(error.clone()));
    assert_eq!(
        Bytecode::preprocess(&[bad], &Layout::new(1, 1, 0).unwrap()).unwrap_err(),
        BytecodeError::Row {
            index: 0,
            source: error
        }
    );
    let immediate = |imm| NormalizedOperands { imm, ..base };
    let rejected: [(Kind, &[i128]); 12] = [
        (Kind::ADD, &[1]),
        (Kind::ADDI, &[-2049, 2048, 1 << 64]),
        (Kind::LB, &[-2049, 2048]),
        (Kind::SB, &[-2049, 2048]),
        (Kind::BEQ, &[-4098, 3, 4096]),
        (Kind::JAL, &[-1_048_578, 1, 1_048_576]),
        (Kind::LUI, &[-2_147_487_744, 1, 2_147_483_648, 1 << 32]),
        (Kind::SLLI, &[-1, 64]),
        (Kind::SLLIW, &[-1, 32]),
        (Kind::SRLI, &[0x400]),
        (Kind::SRAI, &[0x3ff, 0x440]),
        (Kind::SRAIW, &[0x3ff, 0x420]),
    ];
    for (kind, immediates) in rejected {
        for &value in immediates {
            assert_eq!(
                BytecodeRow::from_source(&row(kind, immediate(value)), 0),
                Err(BytecodeRowError::ImmediateOutOfRange {
                    kind,
                    immediate: value
                })
            );
        }
    }
    for value in [-1, i128::from(u64::MAX)] {
        assert_eq!(
            BytecodeRow::from_source(&row(Kind::ADDI, immediate(value)), 0)
                .unwrap()
                .imm,
            u64::MAX
        );
    }
}
