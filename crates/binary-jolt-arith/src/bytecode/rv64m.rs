use jolt_riscv::SourceInstructionKind as Kind;

use super::Mode;
use crate::integer::MOpcode;

impl Mode {
    /// The RV64M instruction of a source kind.
    pub fn for_source(kind: Kind) -> Option<Self> {
        MOpcode::ALL
            .into_iter()
            .find(|opcode| opcode.source_kind() == kind)
            .map(Self::Mul)
    }

    /// Version 2 program-digest opcode: `64 + i` for the `i`-th RV64M
    /// instruction, 80 to 82 for the carry-less flavours and 83 to 85 for the
    /// pair flavours.
    pub(super) fn opcode(self) -> u8 {
        match self {
            Self::Cl(flavour) => 80 + flavour,
            Self::Gf(flavour) => 83 + flavour,
            Self::Mul(opcode) => 64 + opcode as u8,
        }
    }

    /// Checks the flavour catalogue, independently of admission.
    pub fn valid(self) -> bool {
        match self {
            Self::Gf(f) | Self::Cl(f) => f < 3,
            Self::Mul(_) => true,
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests require literal decoded fixtures to succeed"
)]
mod tests {
    use crate::bytecode::{
        tests::decode, Bytecode, BytecodeError, BytecodeRow, LoweringError, LoweringInstruction,
    };
    use crate::{Addon, Configuration, Layout, Variant};

    use super::*;

    // keep: (d) RV64M advice code order
    #[test]
    fn advice_codes_follow_the_block_layout() {
        for (index, (kind, _, _)) in ENCODINGS.into_iter().enumerate() {
            assert_eq!(Mode::for_source(kind).map(Mode::code), Some(index as u32));
        }
        assert_eq!([0, 1, 2].map(|f| Mode::Cl(f).code()), [13, 14, 15]);
        assert_eq!([0, 1, 2].map(|f| Mode::Gf(f).code()), [263, 271, 279]);
    }

    /// The RV64M kinds in program-digest opcode order (`64 + i`), with their
    /// major opcode and `funct3`.
    const ENCODINGS: [(Kind, u32, u32); 13] = [
        (Kind::MUL, 0x33, 0),
        (Kind::MULH, 0x33, 1),
        (Kind::MULHSU, 0x33, 2),
        (Kind::MULHU, 0x33, 3),
        (Kind::DIV, 0x33, 4),
        (Kind::DIVU, 0x33, 5),
        (Kind::REM, 0x33, 6),
        (Kind::REMU, 0x33, 7),
        (Kind::MULW, 0x3b, 0),
        (Kind::DIVW, 0x3b, 4),
        (Kind::DIVUW, 0x3b, 5),
        (Kind::REMW, 0x3b, 6),
        (Kind::REMUW, 0x3b, 7),
    ];

    // keep: (e) RV64M lowering pins every row and rejects a missing family, even for rd = x0
    #[test]
    fn production_lowering_equals_test_lowering_for_every_rv64m_kind() {
        let (rs1, rs2) = (5, 6);
        let mut sources = vec![decode(0x0000_00b3, 0x100)]; // ADD x1,x0,x0
        let mut expected = Vec::new();
        for rd in [3, 0] {
            for (position, &(kind, major, funct3)) in ENCODINGS.iter().enumerate() {
                let pc = 0x100 + 4 * sources.len() as u64;
                let word = 1 << 25
                    | u32::from(rs2) << 20
                    | u32::from(rs1) << 15
                    | funct3 << 12
                    | u32::from(rd) << 7
                    | major;
                let source = decode(word, pc);
                assert_eq!(source.kind(), kind);
                sources.push(source);
                expected.push((pc, rd, position as u64, 64 + position as u8));
            }
        }
        sources.push(decode(0x0000_006f, 0x100 + 4 * sources.len() as u64)); // JAL x0,0
        let as_sources: Vec<_> = sources
            .iter()
            .map(|&source| LoweringInstruction::Source(source))
            .collect();
        let as_families: Vec<_> = sources
            .iter()
            .map(|&source| match Mode::for_source(source.kind()) {
                Some(mode) => {
                    let operands = source.row().operands;
                    LoweringInstruction::Family {
                        pc: source.row().address as u64,
                        mode,
                        rs1: operands.rs1.unwrap(),
                        rs2: operands.rs2.unwrap(),
                        rd: operands.rd.unwrap(),
                    }
                }
                None => LoweringInstruction::Source(source),
            })
            .collect();
        for configuration in [
            Configuration::RV64I.with(Addon::M),
            Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
            Configuration::ALL_ON,
        ] {
            let layout = Layout::new_with_configuration(11, 6, 0x1000, configuration).unwrap();
            let production = Bytecode::preprocess(&sources, &layout).unwrap();
            let lowered = [
                Bytecode::preprocess_descriptors(&as_sources, &layout).unwrap(),
                Bytecode::preprocess_descriptors(&as_families, &layout).unwrap(),
            ];
            for code in &lowered {
                assert_eq!(code.rows(), production.rows(), "{configuration}");
                assert_eq!(code.extent(), production.extent());
                for index in 0..production.rows().len() {
                    assert_eq!(code.family_opcode(index), production.family_opcode(index));
                }
            }
            assert_eq!(production.extent(), 28);
            assert_eq!(production.family_opcode(0), None);
            assert_eq!(production.family_opcode(27), None);
            for &(pc, rd, code, opcode) in &expected {
                let index = production.index_of_pc(pc).unwrap();
                assert_eq!(
                    production.rows()[index],
                    BytecodeRow {
                        variant: Some(if rd == 0 {
                            Variant::NOOP
                        } else {
                            Variant::ADVICE
                        }),
                        mode: (rd != 0).then(|| Mode::Mul(MOpcode::ALL[code as usize])),
                        pc,
                        fall_through_pc: pc + 4,
                        imm: if rd == 0 { 0 } else { code },
                        pc_plus_imm: pc,
                        rs1,
                        rs2,
                        rd,
                        ..BytecodeRow::default()
                    }
                );
                assert_eq!(production.family_opcode(index), Some(opcode));
            }
        }
        // Absent family: admission precedes the rd = x0 rewrite.
        for configuration in Configuration::ALL
            .into_iter()
            .filter(|configuration| !configuration.m())
        {
            let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
            for (position, &source) in sources.iter().enumerate().skip(1).take(26) {
                let absent = BytecodeError::Lowering(LoweringError::AbsentFamily { family: 3 });
                assert_eq!(
                    Bytecode::preprocess(&[source], &layout).unwrap_err(),
                    absent
                );
                assert_eq!(
                    Bytecode::preprocess_descriptors(
                        std::slice::from_ref(&as_families[position]),
                        &layout
                    )
                    .unwrap_err(),
                    absent
                );
            }
        }
    }
}
