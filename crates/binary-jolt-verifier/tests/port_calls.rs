//! Host integration for the one-row memory-call ABI.
#![cfg(not(target_os = "zkvm"))]
#![expect(clippy::unwrap_used, reason = "literal ABI fixtures must be admitted")]

use binary_jolt_arith::bytecode::{LaneTag, LoweringInstruction};
use binary_jolt_arith::{
    Addon, BitsRow, Bytecode, BytecodeError, BytecodeRow, Codec, CodecError, Configuration, Layout,
    LoweringError, MemoryFamily, PortBytecode, PortFixture, Variant,
};
use binary_jolt_verifier::program::{PortProgram, PublicProgram};
use jolt_riscv::SourceInstruction;
use std::ops::Range;

#[path = "port_calls/memory.rs"]
mod memory;

const PC: u64 = 0x1_ffff_fff0;

const WORDS: [u32; 14] = [
    0xc200_000b,
    0xc200_100b,
    0xc200_200b,
    0xc200_300b,
    0xc400_000b,
    0xc400_100b,
    0xc400_200b,
    0xc400_300b,
    0xc400_400b,
    0xc400_500b,
    0xc400_600b,
    0xc400_700b,
    0xc600_000b,
    0xc600_100b,
];

fn calls(
    fixture: PortFixture,
    words: &[u32],
    pc_base: u64,
) -> (Vec<SourceInstruction>, Vec<LoweringInstruction>) {
    let mut source = Vec::new();
    let mut typed = Vec::new();
    for (i, word) in words.iter().enumerate() {
        let pc = pc_base + 4 * i as u64;
        source.push(
            fixture
                .decoder()
                .decode_instruction(*word, pc, false)
                .unwrap(),
        );
        let (family, flavour) = if i < 4 {
            (MemoryFamily::Keccak, i)
        } else {
            (MemoryFamily::Bigint, i - 4)
        };
        typed.push(LoweringInstruction::Call {
            pc,
            family,
            flavour: flavour as u8,
        });
    }

    (source, typed)
}

fn bits(row: &BitsRow, lanes: Range<usize>) -> u64 {
    lanes.enumerate().fold(0, |value, (i, lane)| {
        value | ((row[lane / 64] >> (lane % 64)) & 1) << i
    })
}

// keep: (d) literal call words bind the one-row ABI in both static constructors
#[test]
fn port_call_fixture_decodes_lowers_and_encodes() {
    assert!(PortFixture::new(Configuration::RV64I).is_none());
    let keccak = Configuration::RV64I.with(Addon::Xkeccak);
    for configuration in [keccak, keccak.with(Addon::Xbigint)] {
        let fixture = PortFixture::new(configuration).unwrap();
        let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
        let words = if configuration.xbigint() {
            &WORDS[..]
        } else {
            &WORDS[..4]
        };
        let (source, typed) = calls(fixture, words, PC);
        let from_source = PortBytecode::preprocess(&source, &layout, fixture).unwrap();
        let from_typed = PortBytecode::preprocess_descriptors(&typed, &layout, fixture).unwrap();
        assert_eq!(from_source.rows(), from_typed.rows());
        assert_eq!(from_source.extent(), words.len() as u64);
        assert!(from_source.rows()[words.len()..]
            .iter()
            .all(|row| row.variant.is_none()));
        let public = PortProgram::new(&from_source, &[]).unwrap();
        let descriptors = PortProgram::new(&from_typed, &[]).unwrap();
        assert_eq!(public.program_digest(), descriptors.program_digest());
        if !configuration.xbigint() {
            // SHA3-256 of 129 bytes: the label `binary-jolt-program-v1-configured`,
            // the count 4, then (pc, op, rs1, rs2, rd, imm) = (PC + 4i, 96 + i, 10, 11, 12,
            // 512 + i) for i in 0..4, then the image count as an eight-byte LE zero.
            let hex = "d2baeac91f415273b0eb914ebfc4f241922042b46617167c5a2af0e63f7bffaa";
            let expected: [u8; 32] = std::array::from_fn(|i| {
                u8::from_str_radix(hex.get(2 * i..2 * i + 2).unwrap(), 16).unwrap()
            });
            assert_eq!(*public.program_digest(), expected);
        }
        let mut encoded = vec![BitsRow::default(); from_source.rows().len()];
        public.encode_bytecode(&mut encoded).unwrap();
        let mut typed_bits = vec![BitsRow::default(); from_typed.rows().len()];
        descriptors.encode_bytecode(&mut typed_bits).unwrap();
        assert_eq!(typed_bits, encoded);
        let bytecode = Bytecode::preprocess(&source, &layout).unwrap();
        let registered = PublicProgram::lower(&typed, &layout, vec![], PC).unwrap();
        assert_eq!(public.program_digest(), registered.program_digest());
        assert_eq!(bytecode.rows(), from_source.rows());
        assert_eq!(
            PublicProgram::new(&bytecode, vec![], bytecode.pc_base())
                .unwrap()
                .rows(),
            registered.rows()
        );
        assert_eq!(registered.rows().as_slice(), encoded);

        for (i, (row, packed)) in from_source.decoded_rows().iter().zip(&encoded).enumerate() {
            let pc = PC + 4 * i as u64;
            let (immediate, opcode) = if i < 4 {
                (512 + i, 96 + i)
            } else {
                (768 + i - 4, 112 + i - 4)
            };
            assert_eq!(row.variant, Some(Variant::ADVICE));
            assert_eq!(
                (row.pc, row.fall_through_pc, row.pc_plus_imm),
                (pc, pc + 4, pc)
            );
            assert_eq!(
                (row.rs1, row.rs2, row.rd, row.imm),
                (10, 11, 12, immediate as u64)
            );
            assert!(!row.exit && row.tag.is_none() && row.mode.is_none());
            assert_eq!(from_source.family_opcode(i), Some(opcode as u8));

            // The port-only sheet has 46 selectors followed by three sets of 31 register lanes.
            assert_eq!(bits(packed, 0..46), 1 << 44);
            assert_eq!(bits(packed, 46..77), 1 << 9);
            assert_eq!(bits(packed, 77..108), 1 << 10);
            assert_eq!(bits(packed, 108..139), 1 << 11);
            assert_eq!(bits(packed, 139..173), immediate as u64);
            assert_eq!(bits(packed, 173..205), pc & 0xffff_ffff);
            assert_eq!(bits(packed, 205..208), 1 << ((pc >> 32) - 1));
        }

        let row = from_source.rows()[0];
        let codec = from_source.codec();
        assert_eq!(
            codec.encode(&BytecodeRow {
                variant: None,
                ..row
            }),
            Err(CodecError::AdviceCode)
        );
        for forged in [
            BytecodeRow { imm: 513, ..row },
            BytecodeRow { rs1: 0, ..row },
            BytecodeRow { rs2: 12, ..row },
            BytecodeRow { rd: 11, ..row },
            BytecodeRow { exit: true, ..row },
            BytecodeRow {
                tag: Some(LaneTag { family: 2, tag: 1 }),
                ..row
            },
            BytecodeRow {
                pc_plus_imm: PC + 4,
                ..row
            },
            BytecodeRow {
                fall_through_pc: PC,
                ..row
            },
        ] {
            assert!(codec.encode(&forged).is_err());
        }
        assert_eq!(
            Codec::for_configuration(configuration, 0, PC).encode(&row),
            codec.encode(&row)
        );
        assert!(Codec::for_configuration(Configuration::RV64I, 0, PC)
            .encode(&row)
            .is_err());
        for shift in [7, 15, 20] {
            assert!(fixture
                .decoder()
                .decode_instruction(words[0] | (1 << shift), PC, false)
                .is_err());
        }
        for bad in [0xc200_400b, 0xc600_200b, 0xc800_000b] {
            assert!(fixture
                .decoder()
                .decode_instruction(bad, PC, false)
                .is_err());
        }
        assert!(fixture
            .decoder()
            .decode_instruction(words[0], PC + 2, false)
            .is_err());
        assert!(fixture
            .decoder()
            .decode_instruction(words[0], PC, true)
            .is_err());
        for i in 0..4 {
            let malformed = source[0].map_row(|mut row| {
                match i {
                    0 => row.operands.rs1 = None,
                    1 => row.operands.rs2 = Some(1),
                    2 => row.operands.rd = Some(10),
                    _ => row.operands.imm = 1,
                }
                row
            });
            assert!(PortBytecode::preprocess(&[malformed, source[1]], &layout, fixture).is_err());
        }
        let key = source[0].row().inline;
        let addi = fixture
            .decoder()
            .decode_instruction(0x0010_0093, PC, false)
            .unwrap();
        let missing_key = source[0].map_row(|mut row| {
            row.inline = None;
            row
        });
        let stray_key = addi.map_row(|mut row| {
            row.inline = key;
            row
        });
        let expected = BytecodeError::Lowering(LoweringError::InlineKey { pc: PC });
        for malformed in [missing_key, stray_key] {
            assert_eq!(
                PortBytecode::preprocess(&[malformed, source[1]], &layout, fixture).unwrap_err(),
                expected
            );
            let instructions = [malformed, source[1]].map(LoweringInstruction::Source);
            assert_eq!(
                PortBytecode::preprocess_descriptors(&instructions, &layout, fixture).unwrap_err(),
                expected
            );
        }
        let (flavour, expected) = if configuration.xbigint() {
            (10, LoweringError::Flavour { flavour: 10 })
        } else {
            (0, LoweringError::AbsentFamily { family: 6 })
        };
        let invalid = LoweringInstruction::Call {
            pc: PC,
            family: MemoryFamily::Bigint,
            flavour,
        };
        assert_eq!(
            PortBytecode::preprocess_descriptors(&[invalid], &layout, fixture).unwrap_err(),
            BytecodeError::Lowering(expected)
        );
        if !configuration.xbigint() {
            let scalar = fixture.decoder().with_scalar_fmul().unwrap();
            let fmul = scalar.decode_instruction(0xe073_028b, PC, false).unwrap();
            assert_eq!(scalar.gf_advice_code(fmul.row().inline.unwrap()), Some(256));
            assert!(scalar.decode_instruction(0xe073_000b, PC, false).is_err());
            assert!(fixture
                .decoder()
                .decode_instruction(WORDS[4], PC, false)
                .is_err());
        }
    }
}

// keep: (b) normalized family instructions must retain their 32-bit encoding on both input paths
#[test]
fn port_call_fixture_rejects_compressed_families() {
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint)
        .with(Addon::M)
        .with(Addon::Zbc)
        .with(Addon::Xgf128);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    // KECCAKF, MULMOD, MUL, CLMUL and FMUL128 are all 32-bit words.
    for word in [WORDS[0], WORDS[4], 0x0231_00b3, 0x0a31_10b3, 0xc0c5_070b] {
        let source = fixture
            .decoder()
            .decode_instruction(word, PC, false)
            .unwrap()
            .map_row(|mut row| {
                row.is_compressed = true;
                row
            });
        let expected = BytecodeError::Lowering(LoweringError::CompressedSource { pc: PC });
        assert_eq!(
            PortBytecode::preprocess(&[source], &layout, fixture).unwrap_err(),
            expected
        );
        assert_eq!(
            PortBytecode::preprocess_descriptors(
                &[LoweringInstruction::Source(source)],
                &layout,
                fixture
            )
            .unwrap_err(),
            expected
        );
    }
}

// keep: (b) neither normalized input route may drop a compressed ordinary instruction
#[test]
fn port_call_fixture_rejects_compressed_ordinary_rows() {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let decoder = fixture.decoder();
    let addi = decoder
        .decode_instruction(0x0010_0093, 0x100, false)
        .unwrap()
        .map_row(|mut row| {
            row.is_compressed = true;
            row
        });
    let call = decoder
        .decode_instruction(0xc200_000b, 0x104, false)
        .unwrap();
    let expected = BytecodeError::Lowering(LoweringError::CompressedSource { pc: 0x100 });
    assert_eq!(
        PortBytecode::preprocess(&[addi, call], &layout, fixture).unwrap_err(),
        expected
    );
    let instructions = [addi, call].map(LoweringInstruction::Source);
    assert_eq!(
        PortBytecode::preprocess_descriptors(&instructions, &layout, fixture).unwrap_err(),
        expected
    );
}

// keep: (e) a Keccak-only fixture rejects a bigint call normalized under a wider profile
#[test]
fn port_call_fixture_rejects_normalized_disabled_family() {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let fixture = PortFixture::new(configuration).unwrap();
    let mixed = PortFixture::new(configuration.with(Addon::Xbigint)).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let source = [(WORDS[0], PC), (WORDS[4], PC + 4)]
        .map(|(word, pc)| mixed.decoder().decode_instruction(word, pc, false).unwrap());
    let expected = BytecodeError::Lowering(LoweringError::AbsentFamily { family: 6 });
    assert_eq!(
        PortBytecode::preprocess(&source, &layout, fixture).unwrap_err(),
        expected
    );
    let instructions = source.map(LoweringInstruction::Source);
    assert_eq!(
        PortBytecode::preprocess_descriptors(&instructions, &layout, fixture).unwrap_err(),
        expected
    );
}

// keep: (d) pair and port calls each occupy a text row alongside fused Zicclsm
#[test]
fn port_call_fixture_uses_text_rows_for_register_pairs() {
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xgf128)
        .with(Addon::Zicclsm);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
    let words = [WORDS[0], 0xc0c5_070b, 0x0015_3583]; // KECCAKF, FMUL128 x14,x10,x12, LD x11,1(x10)
    let decoded: Vec<_> = words
        .iter()
        .enumerate()
        .map(|(i, &word)| {
            fixture
                .decoder()
                .decode_instruction(word, PC + 4 * i as u64, false)
                .unwrap()
        })
        .collect();
    let code = PortBytecode::preprocess(&decoded, &layout, fixture).unwrap();
    assert_eq!(code.extent(), 3);
    let [call, pair, load] = code.rows().first_chunk::<3>().unwrap();
    assert_eq!((call.imm, call.exit, call.pc_plus_imm), (512, false, PC));
    assert_eq!((pair.imm, pair.pc_plus_imm), (263, pair.pc));
    assert!(pair.pair);
    assert!(!load.pair);
    assert!(!code
        .rows()
        .iter()
        .any(|row| matches!(row.variant, Some(Variant::CAPADDR | Variant::CAPRET))));
    assert!(!fixture.register_names().any(|name| name == 33));
    let mut packed = vec![BitsRow::default(); code.rows().len()];
    PortProgram::new(&code, &[])
        .unwrap()
        .encode_bytecode(&mut packed)
        .unwrap();
}
