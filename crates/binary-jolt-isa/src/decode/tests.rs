#![expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "decoder fixtures fail the enclosing test on invalid input"
)]

use super::*;
use crate::PortFixture;
use jolt_riscv::uncompress_rv64_instruction;

const RV64I: &Profile = &Profile::RV64I;
const RV64IM: &Profile = &Profile::RV64I.with(BinaryJoltExtension::M);
const RV64IMC: &Profile = &Profile::RV64IMC;

// keep: (d) base instruction encodings match RV64I
#[test]
fn rv64i_decodes_every_base_instruction() {
    let cases = [
        (0x1234_50b7, SourceInstructionKind::LUI), // lui x1,0x12345
        (0x1234_5097, SourceInstructionKind::AUIPC), // auipc x1,0x12345
        (0x0040_00ef, SourceInstructionKind::JAL), // jal x1,4
        (0x0041_00e7, SourceInstructionKind::JALR), // jalr x1,4(x2)
        (0x0031_0263, SourceInstructionKind::BEQ), // beq x2,x3,4
        (0x0031_1263, SourceInstructionKind::BNE), // bne x2,x3,4
        (0x0031_4263, SourceInstructionKind::BLT), // blt x2,x3,4
        (0x0031_5263, SourceInstructionKind::BGE), // bge x2,x3,4
        (0x0031_6263, SourceInstructionKind::BLTU), // bltu x2,x3,4
        (0x0031_7263, SourceInstructionKind::BGEU), // bgeu x2,x3,4
        (0x0041_0083, SourceInstructionKind::LB),  // lb x1,4(x2)
        (0x0041_1083, SourceInstructionKind::LH),  // lh x1,4(x2)
        (0x0041_2083, SourceInstructionKind::LW),  // lw x1,4(x2)
        (0x0041_4083, SourceInstructionKind::LBU), // lbu x1,4(x2)
        (0x0041_5083, SourceInstructionKind::LHU), // lhu x1,4(x2)
        (0x0031_0223, SourceInstructionKind::SB),  // sb x3,4(x2)
        (0x0031_1223, SourceInstructionKind::SH),  // sh x3,4(x2)
        (0x0031_2223, SourceInstructionKind::SW),  // sw x3,4(x2)
        (0x0041_0093, SourceInstructionKind::ADDI), // addi x1,x2,4
        (0x0041_2093, SourceInstructionKind::SLTI), // slti x1,x2,4
        (0x0041_3093, SourceInstructionKind::SLTIU), // sltiu x1,x2,4
        (0x0041_4093, SourceInstructionKind::XORI), // xori x1,x2,4
        (0x0041_6093, SourceInstructionKind::ORI), // ori x1,x2,4
        (0x0041_7093, SourceInstructionKind::ANDI), // andi x1,x2,4
        (0x0041_1093, SourceInstructionKind::SLLI), // slli x1,x2,4
        (0x0041_5093, SourceInstructionKind::SRLI), // srli x1,x2,4
        (0x4041_5093, SourceInstructionKind::SRAI), // srai x1,x2,4
        (0x0031_00b3, SourceInstructionKind::ADD), // add x1,x2,x3
        (0x4031_00b3, SourceInstructionKind::SUB), // sub x1,x2,x3
        (0x0031_10b3, SourceInstructionKind::SLL), // sll x1,x2,x3
        (0x0031_20b3, SourceInstructionKind::SLT), // slt x1,x2,x3
        (0x0031_30b3, SourceInstructionKind::SLTU), // sltu x1,x2,x3
        (0x0031_40b3, SourceInstructionKind::XOR), // xor x1,x2,x3
        (0x0031_50b3, SourceInstructionKind::SRL), // srl x1,x2,x3
        (0x4031_50b3, SourceInstructionKind::SRA), // sra x1,x2,x3
        (0x0031_60b3, SourceInstructionKind::OR),  // or x1,x2,x3
        (0x0031_70b3, SourceInstructionKind::AND), // and x1,x2,x3
        (0x0ff0_000f, SourceInstructionKind::FENCE), // fence iorw,iorw
        (0x0000_0073, SourceInstructionKind::ECALL), // ecall
        (0x0010_0073, SourceInstructionKind::EBREAK), // ebreak
        (0x0041_6083, SourceInstructionKind::LWU), // lwu x1,4(x2)
        (0x0081_3083, SourceInstructionKind::LD),  // ld x1,8(x2)
        (0x0031_3423, SourceInstructionKind::SD),  // sd x3,8(x2)
        (0x0041_009b, SourceInstructionKind::ADDIW), // addiw x1,x2,4
        (0x0041_109b, SourceInstructionKind::SLLIW), // slliw x1,x2,4
        (0x0041_509b, SourceInstructionKind::SRLIW), // srliw x1,x2,4
        (0x4041_509b, SourceInstructionKind::SRAIW), // sraiw x1,x2,4
        (0x0031_00bb, SourceInstructionKind::ADDW), // addw x1,x2,x3
        (0x4031_00bb, SourceInstructionKind::SUBW), // subw x1,x2,x3
        (0x0031_10bb, SourceInstructionKind::SLLW), // sllw x1,x2,x3
        (0x0031_50bb, SourceInstructionKind::SRLW), // srlw x1,x2,x3
        (0x4031_50bb, SourceInstructionKind::SRAW), // sraw x1,x2,x3
    ];
    assert_eq!(cases.len(), 52);
    for (word, kind) in cases {
        let decoded = decode_instruction(word, 0x8000_0000, false, RV64I);
        assert!(
            matches!(decoded.as_ref().map(SourceInstruction::kind), Ok(actual) if actual == kind),
            "{kind:?}: {decoded:?}"
        );
    }
}

// keep: (a) the base profile rejects unavailable instructions
#[test]
fn rv64i_rejects_non_base_instructions_and_unknown_encodings() {
    for (word, kind) in [
        (0x0231_00b3, SourceInstructionKind::MUL), // mul x1,x2,x3
        (0x0031_20af, SourceInstructionKind::AMOADDW), // amoadd.w x1,x3,(x2)
        (0x3051_10f3, SourceInstructionKind::CSRRW), // csrrw x1,mtvec,x2
        (0x3020_0073, SourceInstructionKind::MRET), // mret
        (0x0620_d20b, SourceInstructionKind::Inline), // .insn r 0x0b,5,3,x4,x1,x2
    ] {
        assert!(matches!(
            decode_instruction(word, 0x8000_0000, false, RV64I),
            Err(ProgramError::IllegalSourceInstruction(actual)) if actual == kind
        ));
    }
    assert!(matches!(
        decode_instruction(0xffff_ffff, 0x8000_0000, false, RV64I),
        Err(ProgramError::MalformedImage("unknown RV64 opcode"))
    ));
}

// keep: (a) the profile checks compressed width before decoding
#[test]
fn compressed_legality_precedes_kind_and_alignment_checks() {
    let compressed = 0x0085; // c.addi x1,1
    let word = uncompress_rv64_instruction(compressed);
    assert_eq!(word, 0x0010_8093); // addi x1,x1,1
    for profile in [RV64I, RV64IM] {
        for (word, address) in [(word, 0x8000_0000), (0xffff_ffff, 0x8000_0002)] {
            let result = decode_instruction(word, address, true, profile);
            assert!(matches!(
                result,
                Err(ProgramError::IllegalCompressedInstruction { address: actual }) if actual == address
            ));
        }
    }
    let decoded = decode_instruction(word, 0x8000_0000, true, RV64IMC);
    assert!(matches!(
        decoded.as_ref().map(SourceInstruction::kind),
        Ok(SourceInstructionKind::ADDI)
    ));
}

// keep: (b) compressed fixtures apply the same custom instruction policy to words and kinds
#[test]
fn compressed_profile_admission_agrees_with_decoded_kinds() {
    let advice = SourceInstructionKind::AdviceLB;
    assert!(!RV64IMC.supports_source(advice));
    assert!(matches!(
        decode_instruction(0x0000_005b, 0x100, false, RV64IMC),
        Err(ProgramError::IllegalSourceInstruction(kind)) if kind == advice
    ));
    let success = decode_instruction(JOLT_SUCCESS_WORD, 0x102, false, RV64IMC).unwrap();
    assert_eq!(success.kind(), SourceInstructionKind::JoltSuccess);
    assert!(RV64IMC.supports_source(success.kind()));
}

// keep: (a) source alignment depends on the compressed extension
#[test]
fn alignment_checks_precede_kind_decoding_only_without_rv64c() {
    let nop = 0x0000_0013; // addi x0,x0,0
    for address in [0x8000_0001, 0x8000_0002, 0x8000_0003] {
        for word in [nop, 0xffff_ffff] {
            assert!(matches!(
                decode_instruction(word, address, false, RV64I),
                Err(ProgramError::MalformedImage(
                    "instruction address is not 4-byte aligned"
                ))
            ));
        }
        for is_compressed in [false, true] {
            let decoded = decode_instruction(nop, address, is_compressed, RV64IMC);
            assert!(matches!(
                decoded.as_ref().map(SourceInstruction::kind),
                Ok(SourceInstructionKind::ADDI)
            ));
            let row = decoded.unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(row.row().address, address as usize);
            assert_eq!(row.row().is_compressed, is_compressed);
            assert_eq!(
                row.row().operands,
                NormalizedOperands {
                    rd: Some(0),
                    rs1: Some(0),
                    rs2: None,
                    imm: 0,
                }
            );
            assert!(matches!(
                decode_instruction(0xffff_ffff, address, is_compressed, RV64IMC),
                Err(ProgramError::MalformedImage("unknown RV64 opcode"))
            ));
        }
    }
}

// keep: (d) exact Xkeccak encodings and reserved fields
#[test]
fn xkeccak_exact_words_reserved_fields_and_admission() {
    let profile = &Profile::RV64I.with(BinaryJoltExtension::Xkeccak);
    for (word, flavour) in [
        (0xc200_000b, KeccakCall::KeccakF),
        (0xc200_100b, KeccakCall::KeccakFXor),
        (0xc200_200b, KeccakCall::Sha3_256_64),
        (0xc200_300b, KeccakCall::Keccak256_64),
    ] {
        assert_eq!(flavour.word(), word);
        assert_eq!(KeccakCall::from_word(word), Some(flavour));
        let instruction = decode_instruction(word, 0x100, false, profile).unwrap();
        assert_eq!(instruction.kind(), SourceInstructionKind::Inline);
        assert_eq!(
            instruction.row().inline.and_then(KeccakCall::from_key),
            Some(flavour)
        );
        assert_eq!(
            instruction.row().operands,
            NormalizedOperands {
                rd: Some(0),
                rs1: Some(0),
                rs2: Some(0),
                imm: 0
            }
        );
        for profile in [RV64I, RV64IMC] {
            assert!(matches!(
                decode_instruction(word, 0x100, false, profile),
                Err(ProgramError::IllegalSourceInstruction(_))
            ));
        }
        for shift in [7, 15, 20] {
            for register in 1..32 {
                let word = word | (register << shift);
                assert_eq!(KeccakCall::from_word(word), None);
                assert!(matches!(
                    decode_instruction(word, 0x100, false, profile),
                    Err(ProgramError::MalformedImage(_))
                ));
            }
        }
    }
    for flavour in 4..8 {
        let word = 0xc200_000b | (flavour << 12);
        assert_eq!(KeccakCall::from_word(word), None);
        assert!(decode_instruction(word, 0x100, false, profile).is_err());
    }
    for family in 0x62..=0x6f {
        assert!(decode_instruction((family << 25) | 0x0b, 0x100, false, profile).is_err());
    }
    assert!(decode_instruction(0x0000_000b, 0x100, false, profile).is_err());
}

// keep: (d) exact Xbigint encodings and reserved fields
#[test]
fn xbigint_accepts_only_ten_exact_words_and_requires_its_profile() {
    let bigint = &Profile::RV64IMC.with(BinaryJoltExtension::Xbigint);
    assert!(bigint.supports_source(SourceInstructionKind::Inline));
    for funct7 in 0x62..=0x6f {
        for funct3 in 0..8 {
            let word = (funct7 << 25) | (funct3 << 12) | 0x0b;
            let assigned = funct7 == 0x62 || (funct7 == 0x63 && funct3 < 2);
            assert_eq!(
                decode_instruction(word, 0x100, false, bigint).is_ok(),
                assigned,
                "{word:#x}"
            );
            assert!(decode_instruction(word, 0x100, false, RV64IMC).is_err());
            assert!(decode_instruction(word, 0x100, true, bigint).is_err());
            for shift in [7, 15, 20] {
                for register in 1..32 {
                    assert!(
                        decode_instruction(word | (register << shift), 0x100, false, bigint)
                            .is_err()
                    );
                }
            }
        }
    }
}

// keep: (e) the GF reservation accepts just the explicitly enabled scalar source shape.
#[test]
fn scalar_fmul_fixture_checks_source_registers_and_reserved_shapes() {
    assert!(PortFixture::new(Profile::RV64I).is_none());
    let compressed = PortFixture::new(
        Profile::RV64IMC
            .with(BinaryJoltExtension::Xkeccak)
            .with(BinaryJoltExtension::Xgf128),
    )
    .unwrap();
    assert!(matches!(
        compressed.decode_instruction(0xc0c5_070b, 0x100, true),
        Err(ProgramError::IllegalCompressedInstruction { address: 0x100 })
    ));
    let bigint = PortFixture::new(Profile::RV64I.with(BinaryJoltExtension::Xbigint)).unwrap();
    assert!(bigint.with_scalar_fmul().is_none());
    let profile = Profile::RV64I.with(BinaryJoltExtension::Xkeccak);
    let fixture = PortFixture::new(profile).unwrap();
    let enabled = fixture.with_scalar_fmul().unwrap();
    let word = 0xe073_028b; // FMUL.M rd=x5, rs1=x6, rs2=x7
    let source = enabled.decode_instruction(word, 0x100, false).unwrap();
    assert_eq!(
        enabled.gf_advice_code(source.row().inline.unwrap()),
        Some(256)
    );
    assert_eq!(source.kind(), SourceInstructionKind::Inline);
    assert_eq!(
        source.row().operands,
        NormalizedOperands {
            rs1: Some(6),
            rs2: Some(7),
            rd: Some(5),
            imm: 0,
        }
    );
    assert!(fixture.decode_instruction(word, 0x100, false).is_err());
    assert!(decode_instruction(word, 0x100, false, &profile).is_err());
    assert!(enabled
        .decode_instruction(word & !(31 << 7), 0x100, false)
        .is_err());
    for family in 0x70..=0x7f {
        for shape in 0..8 {
            if (family, shape) == (0x70, 0) {
                continue;
            }
            let reserved = (family << 25) | (shape << 12) | (word & 0x01ff_8fff);
            assert!(matches!(
                enabled.decode_instruction(reserved, 0x100, false),
                Err(ProgramError::MalformedImage(
                    "unsupported GF port operation or shape"
                ))
            ));
        }
    }
}
