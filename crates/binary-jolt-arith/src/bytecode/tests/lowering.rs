use super::*;
use crate::integer::MOpcode;
use crate::MemoryFamily;

fn family(pc: u64, mode: Mode, (rs1, rs2, rd): (u8, u8, u8)) -> LoweringInstruction {
    LoweringInstruction::Family {
        pc,
        mode,
        rs1,
        rs2,
        rd,
    }
}

fn keccak(pc: u64, flavour: u8) -> LoweringInstruction {
    LoweringInstruction::Call {
        family: MemoryFamily::Keccak,
        pc,
        flavour,
    }
}

// keep: (e) Keccak lowering rejects malformed operands and disabled families
#[test]
fn production_keccak_lowering_emits_one_advice_port_row() {
    use crate::Codec;
    use binary_jolt_isa::{decode_instruction, BinaryJoltExtension, Profile};

    let profile = Profile::RV64I.with(BinaryJoltExtension::Xkeccak);
    for (word, code) in [
        (0xc200_000b, 512),
        (0xc200_100b, 513),
        (0xc200_200b, 514),
        (0xc200_300b, 515),
    ] {
        let source = decode_instruction(word, 0x100, false, &profile).unwrap();
        for lowest in [0, 0xffff_fff8] {
            let configuration = Configuration::RV64I.with(Addon::Xkeccak);
            let layout = Layout::new_with_configuration(11, 6, lowest, configuration).unwrap();
            let code_rows = Bytecode::preprocess(std::slice::from_ref(&source), &layout).unwrap();
            let rows = code_rows.rows();
            assert_eq!(rows.iter().filter(|row| row.variant.is_some()).count(), 1);
            assert_eq!(
                (
                    rows[0].variant,
                    rows[0].rs1,
                    rows[0].rs2,
                    rows[0].rd,
                    rows[0].imm
                ),
                (Some(Variant::ADVICE), 10, 11, 12, code)
            );
            assert_eq!((rows[0].tag, rows[0].exit), (None, false));
            let codec = Codec::for_configuration(configuration, lowest, code_rows.pc_base());
            for row in rows {
                assert!(codec.encode(row).is_ok());
            }
        }
        let absent = Layout::new(11, 6, 0).unwrap();
        assert_eq!(
            Bytecode::preprocess(std::slice::from_ref(&source), &absent).unwrap_err(),
            BytecodeError::Lowering(LoweringError::AbsentFamily { family: 2 })
        );
        let enabled =
            Layout::new_with_configuration(11, 6, 0, Configuration::RV64I.with(Addon::Xkeccak))
                .unwrap();
        for (rs1, rs2, rd) in [
            (Some(1), Some(0), Some(0)),
            (Some(0), Some(1), Some(0)),
            (Some(0), Some(0), Some(1)),
            (None, Some(0), Some(0)),
        ] {
            let mut row = *source.row();
            row.operands = NormalizedOperands {
                rs1,
                rs2,
                rd,
                imm: 0,
            };
            let malformed = SourceInstruction::new(Kind::Inline, row);
            assert_eq!(
                Bytecode::preprocess(&[malformed], &enabled).unwrap_err(),
                BytecodeError::Lowering(LoweringError::Encoding { pc: 0x100 })
            );
        }
    }
}

// keep: (e) descriptor construction rejects unknown and disabled Keccak calls
#[test]
fn public_keccak_constructor_rejects_unknown_and_absent_descriptors() {
    use jolt_riscv::SourceInlineKey;

    let base = Layout::new(11, 6, 0).unwrap();
    let enabled =
        Layout::new_with_configuration(11, 6, 0, Configuration::RV64I.with(Addon::Xkeccak))
            .unwrap();
    let unknown = keccak(0x100, 4);
    assert_eq!(
        Bytecode::preprocess_descriptors(std::slice::from_ref(&unknown), &base).unwrap_err(),
        BytecodeError::Lowering(LoweringError::AbsentFamily { family: 2 })
    );
    assert_eq!(
        Bytecode::preprocess_descriptors(&[unknown], &enabled).unwrap_err(),
        BytecodeError::Lowering(LoweringError::Flavour { flavour: 4 })
    );
    let absent_bigint = LoweringError::AbsentFamily { family: 6 };
    let invalid_encoding = || LoweringError::InlineKey { pc: 0x100 };
    for (funct7, funct3, expected) in [
        (0x61, 4, invalid_encoding()),
        (0x62, 4, absent_bigint),
        (0x65, 4, invalid_encoding()),
        (0x70, 0, invalid_encoding()),
        (0, 0, invalid_encoding()),
    ] {
        let source = SourceInstruction::new(
            Kind::Inline,
            SourceInstructionRow {
                address: 0x100,
                inline: Some(SourceInlineKey {
                    opcode: 0x0b,
                    funct7,
                    funct3,
                }),
                operands: NormalizedOperands {
                    rs1: Some(0),
                    rs2: Some(0),
                    rd: Some(0),
                    imm: 0,
                },
                is_compressed: false,
            },
        );
        assert_eq!(
            Bytecode::preprocess(&[source], &enabled).unwrap_err(),
            BytecodeError::Lowering(expected)
        );
    }
}

// keep: (d) lowered extension rows fit the configured wire codec
#[test]
fn lowered_rom_and_descriptor_rows_pass_the_configured_codec() {
    use crate::Codec;

    for configuration in [
        Configuration::RV64I.with(Addon::M),
        Configuration::RV64I.with(Addon::Zicclsm),
        Configuration::RV64I.with(Addon::Zbc),
        Configuration::RV64I.with(Addon::Xgf128),
        Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128),
        Configuration::ALL_ON,
        Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zicclsm)
            .with(Addon::Zbc)
            .with(Addon::Xgf128),
    ] {
        for lowest in [0, 0xffff_fff8, 0x1234_5678_0000_0000] {
            let layout = Layout::new_with_configuration(11, 6, lowest, configuration).unwrap();
            let mut input = vec![LoweringInstruction::Source(decode(0x0002_b183, 0x100))];
            let mut pc = 0x104;
            for mode in [
                Mode::Mul(MOpcode::MUL),
                Mode::Mul(MOpcode::DIVU),
                Mode::Cl(0),
                Mode::Gf(0),
            ] {
                if mode.admit(configuration).is_ok() {
                    input.push(family(pc, mode, (4, 6, 2)));
                    pc += 4;
                }
            }
            let code = Bytecode::preprocess_descriptors(&input, &layout).unwrap();
            let codec = Codec::for_configuration(configuration, lowest, code.pc_base());
            for row in code.rows() {
                assert!(
                    codec.encode(row).is_ok(),
                    "{configuration} at {:#x}: {:?}",
                    row.pc,
                    codec.encode(row)
                );
            }
        }
    }
}

// keep: (e) descriptors reject unavailable families
#[test]
fn descriptor_boundary_rejects_unavailable_families() {
    let layout = Layout::new_with_configuration(11, 6, 0, Configuration::ALL_ON).unwrap();
    for (instruction, family) in [
        (family(0x100, Mode::Gf(0), (4, 6, 2)), 1),
        (family(0x100, Mode::Cl(0), (1, 2, 0)), 4),
        (keccak(0x100, 0), 2),
    ] {
        let lowered = Bytecode::preprocess_descriptors(std::slice::from_ref(&instruction), &layout);
        let lowered = lowered.unwrap();
        assert_eq!(
            lowered.rows()[0].mode,
            if family == 1 { Some(Mode::Gf(0)) } else { None }
        );
        let base = Layout::new(11, 5, 0).unwrap();
        assert_eq!(
            Bytecode::preprocess_descriptors(&[instruction], &base).unwrap_err(),
            BytecodeError::Lowering(LoweringError::AbsentFamily { family })
        );
    }
}

// keep: (e) lowering keeps one text row per family instruction and rejects malformed pairs
#[test]
fn family_modes_equal_literal_text_rows() {
    let configuration = Configuration::ALL_ON;
    let layout = Layout::new_with_configuration(11, 6, 0x1000, configuration).unwrap();
    let instructions = [
        LoweringInstruction::Source(decode(0x0002_b183, 0x100)), // LD x3,0(x5)
        LoweringInstruction::Source(decode(0x0002_a203, 0x104)), // LW x4,0(x5)
        LoweringInstruction::Source(decode(0x0062_9023, 0x108)), // SH x6,0(x5)
        LoweringInstruction::Source(decode(0x0002_b003, 0x10c)), // LD x0,0(x5)
        LoweringInstruction::Source(decode(0x0262_d1b3, 0x110)), // DIVU x3,x5,x6
        LoweringInstruction::Source(decode(0x0262_81b3, 0x114)), // MUL x3,x5,x6
        LoweringInstruction::Source(decode(0x0262_c033, 0x118)), // DIV x0,x5,x6
        family(0x11c, Mode::Gf(0), (4, 6, 2)),
        keccak(0x120, 0),
    ];
    let code = Bytecode::preprocess_descriptors(&instructions, &layout).unwrap();
    assert_eq!(code.extent(), 9);
    let rows = code.rows();
    assert_eq!(
        (
            rows[7].variant,
            rows[7].mode,
            rows[7].pair,
            rows[7].exit,
            rows[7].pc_plus_imm
        ),
        (Some(Variant::ADVICE), Some(Mode::Gf(0)), true, false, 0x11c)
    );
    assert!(rows[9..].iter().all(|row| row.variant.is_none()));
    assert_eq!(
        (rows[8].variant, rows[8].tag),
        (Some(Variant::ADVICE), None)
    );
    assert_eq!(rows[10].variant, None);
    assert_eq!(rows[0].pc_plus_imm, rows[0].pc);
    assert_eq!(
        (rows[4].mode, rows[4].imm),
        (Some(Mode::Mul(MOpcode::DIVU)), 5)
    );
    assert_eq!(
        (rows[5].mode, rows[5].imm),
        (Some(Mode::Mul(MOpcode::MUL)), 0)
    );
    assert_eq!((rows[6].variant, rows[6].mode), (Some(Variant::NOOP), None));
    for (index, row) in code.decoded_rows().iter().enumerate() {
        assert_eq!(code.index_of_pc(row.pc), Some(index));
        assert_eq!(code.pc_at_index(index), Some(row.pc));
        assert_eq!(code.index_of_pc(row.pc + 2), None);
    }
    assert_eq!(code.index_of_pc(0x124), None);
    assert_eq!(code.pc_at_index(10), Some(0x129));
    for (registers, bad) in [((3, 4, 6), 3), ((2, 0, 6), 0)] {
        let (rd, rs1, rs2) = registers;
        let input = [family(0x100, Mode::Gf(0), (rs1, rs2, rd))];
        assert_eq!(
            Bytecode::preprocess_descriptors(&input, &layout).unwrap_err(),
            BytecodeError::Lowering(LoweringError::RegisterPair {
                pc: 0x100,
                register: bad
            })
        );
    }
}

// keep: (d) carryless and call descriptor payloads
#[test]
fn every_pair_carryless_and_call_flavour_has_its_exact_payload() {
    for flavour in 0..3 {
        let layout = Layout::new_with_configuration(11, 6, 0, Configuration::ALL_ON).unwrap();
        let code = Bytecode::preprocess_descriptors(
            &[
                family(0x100, Mode::Gf(flavour), (4, 6, 2)),
                family(0x104, Mode::Cl(flavour), (1, 2, 3)),
                family(0x108, Mode::Cl(flavour), (1, 2, 0)),
                keccak(0x10c, flavour),
            ],
            &layout,
        )
        .unwrap();
        assert_eq!(code.rows()[0].mode, Some(Mode::Gf(flavour)));
        assert!(code.rows()[0].pair);
        assert_eq!(code.rows()[4].variant, None);
        assert_eq!(code.rows()[1].mode, Some(Mode::Cl(flavour)));
        assert_eq!(
            (
                code.rows()[2].variant,
                code.rows()[2].mode,
                code.rows()[2].tag
            ),
            (Some(Variant::NOOP), None, None)
        );
        assert_eq!(code.extent(), 4);
        assert_eq!(
            (code.rows()[3].variant, code.rows()[3].tag),
            (Some(Variant::ADVICE), None)
        );
    }
}

// keep: (e) the port codec rejects a value load that names x0 as its destination
#[test]
fn port_codec_rejects_value_load_with_x0_destination() {
    use crate::{Codec, CodecError, PortFixture};
    use binary_jolt_isa::decode_instruction;

    let configuration = Configuration::RV64I
        .with(Addon::Zicclsm)
        .with(Addon::Xbigint);
    // ld x1, 7(x2)
    let source =
        decode_instruction(0x0071_3083, 0x100, false, &configuration.source_profile()).unwrap();
    let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
    let code_rows = Bytecode::preprocess(std::slice::from_ref(&source), &layout).unwrap();
    let ld = *code_rows
        .rows()
        .iter()
        .find(|row| row.variant == Some(Variant::LD))
        .unwrap();
    assert_eq!(ld.rd, 1);
    let codec = Codec::for_port_fixture(
        PortFixture::new(configuration).unwrap(),
        0,
        code_rows.pc_base(),
    );
    assert!(codec.encode(&ld).is_ok());
    assert_eq!(
        codec.encode(&BytecodeRow { rd: 0, ..ld }),
        Err(CodecError::LoadX0Variant)
    );
}
