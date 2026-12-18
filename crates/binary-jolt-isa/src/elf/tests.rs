use super::{
    check_writable_overlap_parallel, decode_data_holes_parallel, decode_data_holes_with_spawn,
    decode_elf, decode_elf_instructions_with_mode, decode_elf_with_mode,
    decode_elf_words_with_mode, merge_ranges, DecodeMode, ImageWords, SectionSpanIndex,
};
use crate::{
    admit_advice_elf, decode_instruction, AdmittedAdviceElf, BinaryJoltExtension, Profile,
};
use common::constants::RAM_START_ADDRESS;
use jolt_program::{image::Rv64ProgramImage, preprocess::PreprocessingError, ProgramError};
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    ops::Range,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::atomic::{AtomicUsize, Ordering},
};

const SHSTRTAB: &[u8] = b"\0.text\0.data\0.shstrtab\0";
const TEXT_NAME: u32 = 1;
const DATA_NAME: u32 = 7;
const SHSTRTAB_NAME: u32 = 13;
const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHT_NOBITS: u32 = 8;
const STB_LOCAL_FUNC: u8 = 0x02;
const STB_GLOBAL_NOTYPE: u8 = 0x10;
const SHT_SYMTAB: u32 = 2;

struct TestSection {
    name_offset: u32,
    section_type: u32,
    flags: u64,
    address: u64,
    data: Vec<u8>,
    size_override: Option<u64>,
}

fn text_section(address: u64, data: &[u8]) -> TestSection {
    TestSection {
        name_offset: TEXT_NAME,
        section_type: SHT_PROGBITS,
        flags: SHF_ALLOC | SHF_EXECINSTR,
        address,
        data: data.to_vec(),
        size_override: None,
    }
}

fn data_section(address: u64, data: &[u8]) -> TestSection {
    TestSection {
        name_offset: DATA_NAME,
        section_type: SHT_PROGBITS,
        flags: SHF_ALLOC | SHF_WRITE,
        address,
        data: data.to_vec(),
        size_override: None,
    }
}

fn bss_section(address: u64, size: u64) -> TestSection {
    TestSection {
        section_type: SHT_NOBITS,
        size_override: Some(size),
        ..data_section(address, &[])
    }
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_section_header(
    out: &mut Vec<u8>,
    name_offset: u32,
    sh_type: u32,
    flags: u64,
    address: u64,
    offset: u64,
    size: u64,
) {
    push_u32(out, name_offset);
    push_u32(out, sh_type);
    push_u64(out, flags);
    push_u64(out, address);
    push_u64(out, offset);
    push_u64(out, size);
    push_u32(out, 0); // sh_link
    push_u32(out, 0); // sh_info
    push_u64(out, 0); // sh_addralign
    push_u64(out, 0); // sh_entsize
}

/// Hand-assembles a minimal ELF64 image: header, section header table
/// (null + user sections + .shstrtab), then section contents.
fn build_elf64(sections: &[TestSection]) -> Vec<u8> {
    let section_count = sections.len() as u64 + 2;
    let shstrtab_offset = 64 + section_count * 64;
    let mut data_offset = shstrtab_offset + SHSTRTAB.len() as u64;

    let mut out = Vec::new();
    out.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]); // ELF64, little-endian
    out.extend_from_slice(&[0u8; 8]);
    push_u16(&mut out, 2); // e_type: EXEC
    push_u16(&mut out, 243); // e_machine: RISC-V
    push_u32(&mut out, 1); // e_version
    push_u64(&mut out, RAM_START_ADDRESS); // e_entry
    push_u64(&mut out, 0); // e_phoff
    push_u64(&mut out, 64); // e_shoff
    push_u32(&mut out, 0); // e_flags
    push_u16(&mut out, 64); // e_ehsize
    push_u16(&mut out, 0); // e_phentsize
    push_u16(&mut out, 0); // e_phnum
    push_u16(&mut out, 64); // e_shentsize
    push_u16(&mut out, section_count as u16); // e_shnum
    push_u16(&mut out, section_count as u16 - 1); // e_shstrndx

    push_section_header(&mut out, 0, 0, 0, 0, 0, 0);
    for section in sections {
        let size = section.size_override.unwrap_or(section.data.len() as u64);
        push_section_header(
            &mut out,
            section.name_offset,
            section.section_type,
            section.flags,
            section.address,
            data_offset,
            size,
        );
        data_offset += section.data.len() as u64;
    }
    push_section_header(
        &mut out,
        SHSTRTAB_NAME,
        SHT_STRTAB,
        0,
        0,
        shstrtab_offset,
        SHSTRTAB.len() as u64,
    );

    out.extend_from_slice(SHSTRTAB);
    for section in sections {
        out.extend_from_slice(&section.data);
    }
    assert_eq!(
        out.len() as u64,
        data_offset,
        "fixture layout is inconsistent"
    );
    out
}

/// Symbols are `(address, name, st_info, st_shndx)`.
fn build_elf64_with_symbols(
    mut sections: Vec<TestSection>,
    symbols: &[(u64, &str, u8, u16)],
) -> Vec<u8> {
    let strtab_index = sections.len() as u32 + 1;
    let symtab_index = strtab_index + 1;
    let mut strings = vec![0];
    let mut entries = vec![0; 24];
    for &(address, name, info, shndx) in symbols {
        push_u32(&mut entries, strings.len() as u32);
        entries.extend_from_slice(&[info, 0]);
        push_u16(&mut entries, shndx);
        push_u64(&mut entries, address);
        push_u64(&mut entries, 0);
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
    }
    for (section_type, data) in [(SHT_STRTAB, strings), (SHT_SYMTAB, entries)] {
        sections.push(TestSection {
            name_offset: 0,
            section_type,
            flags: 0,
            address: 0,
            data,
            size_override: None,
        });
    }
    let mut elf = build_elf64(&sections);
    let header = 64 + symtab_index as usize * 64;
    elf[header + 40..header + 44].copy_from_slice(&strtab_index.to_le_bytes());
    elf[header + 44..header + 48].copy_from_slice(&(symbols.len() as u32 + 1).to_le_bytes());
    elf[header + 56..header + 64].copy_from_slice(&24u64.to_le_bytes());
    elf
}

/// Address offsets from the RAM start, and kinds, of the decoded instructions.
fn rows(image: &Rv64ProgramImage) -> Vec<(u64, Kind)> {
    let row = |instruction: &SourceInstruction| {
        let address = instruction.row().address as u64;
        (address - RAM_START_ADDRESS, instruction.kind())
    };
    image.instructions.iter().map(row).collect()
}

#[track_caller]
fn assert_malformed<T>(result: Result<T, ProgramError>, expected: &str) {
    assert!(
        matches!(result, Err(ProgramError::MalformedImage(message)) if message == expected),
        "expected {expected:?}"
    );
}

/// Minimal valid ELF32 header (class = ELFCLASS32, no sections).
fn build_elf32() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x7f, b'E', b'L', b'F', 1, 1, 1, 0]);
    out.extend_from_slice(&[0u8; 8]);
    push_u16(&mut out, 2); // e_type: EXEC
    push_u16(&mut out, 243); // e_machine: RISC-V
    push_u32(&mut out, 1); // e_version
    push_u32(&mut out, 0x8000_0000); // e_entry
    push_u32(&mut out, 0); // e_phoff
    push_u32(&mut out, 0); // e_shoff
    push_u32(&mut out, 0); // e_flags
    push_u16(&mut out, 52); // e_ehsize
    push_u16(&mut out, 0); // e_phentsize
    push_u16(&mut out, 0); // e_phnum
    push_u16(&mut out, 40); // e_shentsize
    push_u16(&mut out, 0); // e_shnum
    push_u16(&mut out, 0); // e_shstrndx
    out
}

// keep: (c) merged ranges are sorted and preserve the union without internal seams
#[test]
fn merge_ranges_returns_the_sorted_disjoint_union() {
    for (ranges, expected) in [
        (
            vec![(30, 40), (0, 5), (10, 20)],
            vec![(0, 5), (10, 20), (30, 40)],
        ),
        (vec![(0, 10), (10, 20)], vec![(0, 20)]),
        (vec![(0, 15), (10, 20)], vec![(0, 20)]),
        (vec![(0, 100), (10, 20)], vec![(0, 100)]),
        (vec![(5, 9), (5, 9)], vec![(5, 9)]),
        (vec![(20, 30), (0, 10), (10, 20)], vec![(0, 30)]),
    ] {
        assert_eq!(merge_ranges(ranges.clone()), expected, "{ranges:?}");
    }
}

// keep: (d) adjacent text sections can split an instruction
#[test]
fn decode_elf_decodes_instruction_spanning_adjacent_text_sections() {
    // `addi ra,ra,1` split across two adjacent sections in reverse order.
    let elf = build_elf64(&[
        text_section(RAM_START_ADDRESS + 2, &[0x10, 0x00]),
        text_section(RAM_START_ADDRESS, &[0x93, 0x80]),
    ]);
    let image = decode_elf(&elf, &Profile::RV64IMC).expect("merged text ranges must decode");
    assert_eq!(rows(&image), [(0, Kind::ADDI)]);
    assert_eq!(image.instructions[0].row().operands.imm, 1);
}

// keep: (c) sorted sparse RAM uses relative word boundaries and the last byte at a tie
#[test]
fn sparse_image_words_use_the_supplied_base() {
    let image = Rv64ProgramImage {
        memory_init: vec![(10, 1), (17, 2), (18, 3), (18, 4), (26, 0), (810, 5)],
        ..Rv64ProgramImage::default()
    };
    assert_eq!(
        image.image_words(10).expect("RAM"),
        [(0, 1 | (2 << 56)), (1, 4), (100, 5)]
    );
}

// keep: (c) later overlapping sections replace text and RAM bytes without reordering the image
#[test]
fn overlapping_sections_preserve_last_write() {
    let base = RAM_START_ADDRESS;
    let elf = build_elf64(&[
        text_section(base, &[0x93, 0x80, 0x20, 0x00]),
        data_section(base + 24, &[7]),
        text_section(base + 2, &[0x10]),
        data_section(base + 24, &[0]),
    ]);
    let image = decode_elf_with_mode(&elf, &Profile::RV64I, DecodeMode::DataHoles)
        .expect("overlapping text");
    assert_eq!(image.instructions[0].row().operands.imm, 1);
    assert_eq!(image.memory_init[4], (base + 24, 7));
    assert_eq!(image.memory_init[5], (base + 2, 0x10));
    assert_eq!(image.image_words(base).expect("RAM"), [(0, 0x0010_8093)]);
    assert_malformed(
        image.image_words(base + 1),
        "image address is below the RAM base",
    );
}

// keep: (e) writable bytes may not share an instruction word or sit between mapped code regions
#[test]
fn decode_elf_rejects_writable_sections_near_code() {
    let nop = [0x01, 0x00];
    for (writable, mode, message) in [
        (
            [
                data_section(RAM_START_ADDRESS + 4, &[0xaa]),
                bss_section(RAM_START_ADDRESS + 6, 2),
            ],
            Some(DecodeMode::Strict),
            "writable section shares a protected code doubleword",
        ),
        (
            [
                data_section(RAM_START_ADDRESS + 8, &[0xaa; 8]),
                bss_section(RAM_START_ADDRESS + 8, 8),
            ],
            None,
            "writable section overlaps the protected code region",
        ),
    ] {
        for writable in writable {
            let mut sections = vec![text_section(RAM_START_ADDRESS, &nop), writable];
            let result = if let Some(mode) = mode {
                decode_elf_with_mode(&build_elf64(&sections), &Profile::RV64IMC, mode)
            } else {
                sections.push(text_section(RAM_START_ADDRESS + 16, &nop));
                decode_elf(&build_elf64(&sections), &Profile::RV64IMC)
            };
            assert_malformed(result, message);
        }
    }
}

// keep: (a) text padding does not protect a RAM word, and read-only data may share an instruction word
#[test]
fn decode_elf_allows_padding_and_read_only_neighbors() {
    let padded = [0x01, 0x00, 0, 0, 0, 0, 0, 0, 0, 0];
    let rodata = TestSection {
        flags: SHF_ALLOC,
        ..data_section(RAM_START_ADDRESS + 2, &[0xaa, 0xbb])
    };
    for (text, neighbor) in [
        (
            &padded[..],
            data_section(RAM_START_ADDRESS + 10, &[0xaa, 0xbb]),
        ),
        (&padded[..2], rodata),
    ] {
        let elf = build_elf64(&[text_section(RAM_START_ADDRESS, text), neighbor]);
        let image = decode_elf(&elf, &Profile::RV64IMC).expect("neighboring bytes may load");
        assert_eq!(image.instructions.len(), 1, "{} text bytes", text.len());
    }
}

// keep: (e) advised execution protects the entire source extent
#[test]
fn advised_elf_rejects_writable_data_and_bss_in_source_holes() {
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    let memory = MemoryLayout::new(&MemoryConfig {
        program_size: Some(0x1000),
        ..Default::default()
    });
    let overlap = "writable section overlaps the protected code region";
    for data in [
        data_section(RAM_START_ADDRESS + 8, &[0xaa]),
        bss_section(RAM_START_ADDRESS + 8, 8),
    ] {
        let elf = build_elf64(&[
            text_section(RAM_START_ADDRESS, &0x13_u32.to_le_bytes()),
            data,
            text_section(RAM_START_ADDRESS + 16, &0x6f_u32.to_le_bytes()),
        ]);
        assert!(decode_elf_with_mode(&elf, &Profile::RV64I, DecodeMode::Strict).is_ok());
        assert_malformed(
            AdmittedAdviceElf::decode(
                &elf,
                MemoryConfig::default(),
                &Profile::RV64I,
                DecodeMode::Strict,
            ),
            overlap,
        );
        assert_malformed(
            admit_advice_elf(&elf, &memory, RAM_START_ADDRESS, 5),
            overlap,
        );
    }
    let elf = build_elf64(&[
        text_section(RAM_START_ADDRESS, &0x13_u32.to_le_bytes()),
        data_section(RAM_START_ADDRESS + 8, &[0xaa]),
    ]);
    assert!(admit_advice_elf(&elf, &memory, RAM_START_ADDRESS, 1).is_ok());
}

// keep: (a) sections below RAM do not contribute instructions, bytes, or extents
#[test]
fn decode_elf_ignores_sections_below_ram_start() {
    let elf = build_elf64(&[text_section(0x1000, &[0x01, 0x45])]);
    let image = decode_elf(&elf, &Profile::RV64IMC).expect("image must decode");
    assert_eq!(image.instructions, []);
    assert_eq!(image.memory_init, []);
    assert_eq!(image.program_end, RAM_START_ADDRESS);
}

// keep: (d) the instruction stream requires even byte addresses
#[test]
fn decode_elf_requires_even_instruction_addresses_in_all_profiles() {
    let nop = 0x0000_0013u32;
    for profile in [
        &Profile::RV64I,
        &Profile::RV64I.with(BinaryJoltExtension::M),
        &Profile::RV64IMC,
    ] {
        let even = build_elf64(&[text_section(RAM_START_ADDRESS, &nop.to_le_bytes())]);
        assert!(decode_elf(&even, profile).is_ok());
        let address = RAM_START_ADDRESS + 1;
        let odd = build_elf64(&[text_section(address, &nop.to_le_bytes())]);
        assert!(matches!(
            decode_elf(&odd, profile),
            Err(ProgramError::Preprocessing(PreprocessingError::InvalidBytecodeAddress(got))) if got == address as usize
        ));
    }
}

// keep: (d) incomplete halfwords and incomplete 32-bit instructions have separate decode errors
#[test]
fn decode_elf_rejects_truncated_text_sections() {
    for (text, message) in [
        // c.nop followed by a dangling byte
        (&[0x01, 0x00, 0x13][..], "truncated instruction halfword"),
        // low halfword of `addi ra,ra,1`; bits [1:0] = 0b11 announce a 32-bit instruction word
        (&[0x93, 0x80], "truncated RV64 instruction word"),
    ] {
        let elf = build_elf64(&[text_section(RAM_START_ADDRESS, text)]);
        assert_malformed(decode_elf(&elf, &Profile::RV64IMC), message);
    }
}

// keep: (a) compressed instructions require a compressed profile
#[test]
fn decode_elf_enforces_compressed_profile_legality() {
    let compressed = 0x0085u16; // c.addi x1,1
    let elf = build_elf64(&[text_section(RAM_START_ADDRESS, &compressed.to_le_bytes())]);
    for profile in [
        &Profile::RV64I,
        &Profile::RV64I.with(BinaryJoltExtension::M),
    ] {
        assert!(matches!(
            decode_elf(&elf, profile),
            Err(ProgramError::IllegalCompressedInstruction { address }) if address == RAM_START_ADDRESS
        ));
    }
    let image = decode_elf(&elf, &Profile::RV64IMC).expect("compressed profile accepts c.addi");
    assert_eq!(rows(&image), [(0, Kind::ADDI)]);
    let instruction = &image.instructions[0];
    assert!(instruction.row().is_compressed);
    assert_eq!(instruction.row().operands.rd, Some(1));
    assert_eq!(instruction.row().operands.rs1, Some(1));
    assert_eq!(instruction.row().operands.imm, 1);
}

// keep: (a) instruction alignment depends on the profile
#[test]
fn decode_elf_enforces_alignment_only_without_rv64c() {
    let nop = 0x0000_0013u32; // addi x0,x0,0
    let elf = build_elf64(&[text_section(0x8000_0002, &nop.to_le_bytes())]);
    assert_malformed(
        decode_elf(&elf, &Profile::RV64I),
        "instruction address is not 4-byte aligned",
    );
    let image =
        decode_elf(&elf, &Profile::RV64IMC).expect("compressed profile permits 2-byte alignment");
    assert_eq!(rows(&image), [(2, Kind::ADDI)]);
    assert!(!image.instructions[0].row().is_compressed);
}

// keep: (a) source modes preserve bytes and differ in instruction admission
#[test]
fn executable_data_slots_and_fragments() {
    enum Rejection {
        Compressed(u64),
        Malformed(&'static str),
        Mul,
        None,
    }
    let addi = 0x0010_0093_u32.to_le_bytes();
    let jal = 0x0000_006f_u32.to_le_bytes();
    let mut cases = Vec::new();
    for (data, rejection, extra) in [
        (0x8000_0010_u64, Rejection::Compressed(4), false),
        (0x8001_0000, Rejection::Compressed(6), false),
        (
            0x8003_0000,
            Rejection::Malformed("instruction address is not 4-byte aligned"),
            false,
        ),
        (0x0000_0013_8000_0010, Rejection::Compressed(4), true),
    ] {
        let bytes = [addi.as_slice(), &data.to_le_bytes(), &jal].concat();
        let mut expected = vec![(0, Kind::ADDI)];
        if extra {
            expected.push((8, Kind::ADDI));
        }
        expected.push((12, Kind::JAL));
        cases.push((RAM_START_ADDRESS, bytes, rejection, expected));
    }
    for (word, rejection) in [
        (0x0220_81b3_u32, Rejection::Mul),
        (0x0000_0085, Rejection::Compressed(4)),
        (0, Rejection::None),
        (0xffff_ffff, Rejection::Malformed("unknown RV64 opcode")),
    ] {
        cases.push((
            RAM_START_ADDRESS,
            [addi.as_slice(), &word.to_le_bytes(), &jal].concat(),
            rejection,
            vec![(0, Kind::ADDI), (8, Kind::JAL)],
        ));
    }
    cases.push((
        RAM_START_ADDRESS,
        [0, 0, 0x13, 0, 0, 0, 0, 0].into_iter().chain(jal).collect(),
        Rejection::Malformed("instruction address is not 4-byte aligned"),
        vec![(8, Kind::JAL)],
    ));
    for (tail, error) in [
        (&[0x13, 0][..], "truncated RV64 instruction word"),
        (&[0x13][..], "truncated instruction halfword"),
    ] {
        cases.push((
            RAM_START_ADDRESS,
            [addi.as_slice(), &jal, tail].concat(),
            Rejection::Malformed(error),
            vec![(0, Kind::ADDI), (4, Kind::JAL)],
        ));
    }
    cases.push((
        RAM_START_ADDRESS + 2,
        [&[0, 0][..], &jal].concat(),
        Rejection::None,
        vec![(4, Kind::JAL)],
    ));
    cases.push((
        0x8000_0000,
        vec![0x10, 0, 0, 0x80, 0, 0, 0, 0],
        Rejection::Compressed(0),
        Vec::new(),
    ));
    for (start, bytes, rejection, expected) in cases {
        let elf = build_elf64(&[text_section(start, &bytes)]);
        let strict = decode_elf_with_mode(&elf, &Profile::RV64I, DecodeMode::Strict);
        match rejection {
            Rejection::Compressed(offset) => assert!(matches!(
                strict, Err(ProgramError::IllegalCompressedInstruction { address })
                    if address == RAM_START_ADDRESS + offset
            )),
            Rejection::Malformed(expected) => assert_malformed(strict, expected),
            Rejection::Mul => assert!(matches!(
                strict,
                Err(ProgramError::IllegalSourceInstruction(Kind::MUL))
            )),
            Rejection::None => {
                let strict = strict.expect("strict padding decodes");
                assert_eq!(rows(&strict), expected);
            }
        }
        let image = decode_elf_with_mode(&elf, &Profile::RV64I, DecodeMode::DataHoles)
            .expect("data slots decode");
        assert_eq!(rows(&image), expected);
        assert_eq!(
            image.memory_init,
            bytes
                .iter()
                .enumerate()
                .map(|(offset, byte)| (start + offset as u64, *byte))
                .collect::<Vec<_>>()
        );
        assert_eq!(image.program_end, start + bytes.len() as u64);
        assert_eq!(image.entry_address, RAM_START_ADDRESS);
    }
}

// keep: (c) source modes return independently specified, unexpanded instruction rows and bytes
#[test]
fn executable_instruction_values_in_each_decode_mode() {
    let bytes = [
        0x93, 0, 0x10, 0, // addi x1,x0,1
        0xb3, 0x10, 0x31, 0, // sll x1,x2,x3
        0x6f, 0, 0, 0, // jal x0,0
    ];
    let elf = build_elf64(&[text_section(0x8000_0000, &bytes)]);
    let row = |kind, address, rs1, rs2, rd, imm| {
        SourceInstruction::new(
            kind,
            SourceInstructionRow {
                address,
                operands: NormalizedOperands { rs1, rs2, rd, imm },
                inline: None,
                is_compressed: false,
            },
        )
    };
    let expected_instructions = [
        row(Kind::ADDI, 0x8000_0000, Some(0), None, Some(1), 1),
        row(Kind::SLL, 0x8000_0004, Some(2), Some(3), Some(1), 0),
        row(Kind::JAL, 0x8000_0008, None, None, Some(0), 0),
    ];
    let expected_memory: Vec<_> = (0x8000_0000_u64..).zip(bytes).collect();
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let image = decode_elf_with_mode(&elf, &Profile::RV64I, mode)
            .expect("aligned base instructions decode in each mode");
        assert_eq!(image.instructions, expected_instructions);
        assert_eq!(image.memory_init, expected_memory);
        assert_eq!(image.program_end, 0x8000_000c);
        assert_eq!(image.entry_address, 0x8000_0000);
    }
}

// keep: (a) DataHoles validates the profile before parsing and applies it to each slot
#[test]
fn data_slots_apply_profile_before_parsing_and_at_each_word() {
    let text = [0x0010_0093_u32, 0x0220_81b3, 0x0000_006f];
    let bytes: Vec<_> = text.into_iter().flat_map(u32::to_le_bytes).collect();
    let elf = build_elf64(&[text_section(RAM_START_ADDRESS, &bytes)]);
    for bytes in [&elf[..], b"no ELF"] {
        assert_malformed(
            decode_elf_with_mode(bytes, &Profile::RV64IMC, DecodeMode::DataHoles),
            "decode mode unsupported by profile",
        );
    }
    let image = decode_elf_with_mode(
        &elf,
        &Profile::RV64I.with(BinaryJoltExtension::M),
        DecodeMode::DataHoles,
    )
    .expect("M profile accepts MUL slot");
    assert_eq!(image.instructions.len(), 3);
    assert_eq!(image.instructions[1].kind(), Kind::MUL);
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let decode = |elf: &[u8]| decode_elf_with_mode(elf, &Profile::RV64I, mode);
        assert_malformed(decode(b"no ELF"), "invalid ELF object");
        assert!(matches!(
            decode(&build_elf32()),
            Err(ProgramError::UnsupportedArchitecture(
                "jolt-program supports RV64/ELF64 program images only"
            ))
        ));
        let mut section = text_section(RAM_START_ADDRESS, &[0x13]);
        section.size_override = Some(0x1000);
        assert_malformed(
            decode(&build_elf64(&[section])),
            "section data is not readable",
        );
        for section in [
            TestSection {
                size_override: Some(8),
                ..text_section(u64::MAX - 3, &[])
            },
            TestSection {
                flags: SHF_ALLOC,
                ..bss_section(u64::MAX - 3, 8)
            },
        ] {
            assert_malformed(
                decode(&build_elf64(&[section])),
                "section extent overflows address space",
            );
        }
    }
}

// keep: (d) mapping symbols skip data ranges, preserve their loaded bytes, resume code after a data
// halfword, and obey ELF section, type, binding and precedence rules
#[test]
fn decode_elf_applies_mapping_symbols_to_their_own_section() {
    let start = RAM_START_ADDRESS;
    let mixed = [
        0x13, 0x05, 0x10, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x13, 0x05, 0x20, 0x00, 0x13,
        0x05, 0x30, 0x00,
    ];
    for (text, symbols, expected) in [
        (
            &[0x6f, 0x00, 0x60, 0x00, 0x03, 0x00, 0x05, 0x45][..],
            &[
                (start + 4, "$d", 0, 1),
                (start + 6, "$xrv64i2p1_m2p0_a2p1_c2p0", 0, 1),
            ][..],
            &[0, 6][..],
        ),
        (
            &mixed,
            &[
                (start, "$x", 0, 1),
                (start + 4, "$d.1", 0, 1),
                (start + 10, "$x.1", 0, 1),
                (start + 14, "$d", 0, 1),
            ],
            &[0, 10],
        ),
        (
            &mixed,
            &[
                // Unsorted, and a tie at 10 resolves to code regardless of order.
                (start + 10, "$x.1", 0, 1),
                (start + 10, "$d", 0, 1),
                (start + 4, "$d.1", 0, 1),
                // Outside the section, or not mapping symbols of this section.
                (start - 4, "$d", 0, 1),
                (start + 18, "$d", 0, 1),
                (start + 14, "$d", STB_GLOBAL_NOTYPE, 1),
                (start + 14, "$d", STB_LOCAL_FUNC, 1),
                (start + 14, "$d", 0, 2),
            ],
            &[0, 10, 14],
        ),
    ] {
        let sections = vec![
            text_section(start, text),
            data_section(start + 0x100, &[0; 4]),
        ];
        let elf = build_elf64_with_symbols(sections, symbols);
        let image = decode_elf(&elf, &Profile::RV64IMC).expect("data must not reject the image");
        let offsets: Vec<_> = rows(&image).into_iter().map(|(offset, _)| offset).collect();
        assert_eq!(offsets, expected, "{symbols:?}");
        assert!(
            (start..)
                .zip(text.iter().copied())
                .all(|byte| image.memory_init.contains(&byte)),
            "{symbols:?}"
        );
    }
}

// keep: (a) image word indexing requires addresses inside the RAM domain
#[test]
fn image_words_rejects_an_address_below_the_ram_base() {
    let image = Rv64ProgramImage {
        memory_init: vec![(7, 1)],
        ..Rv64ProgramImage::default()
    };
    assert_malformed(
        ImageWords::image_words(&image, 8),
        "image address is below the RAM base",
    );
}

// keep: (c) direct ELF word folding and byte-list folding agree across aligned, unaligned, and overlapping sections
#[test]
fn direct_section_words_match_byte_folding_across_layouts() {
    let addi = 0x0010_0093_u32.to_le_bytes();
    let jal = 0x0000_006f_u32.to_le_bytes();
    let text = [addi.as_slice(), &jal].concat();
    let ro = TestSection {
        flags: SHF_ALLOC,
        ..data_section(RAM_START_ADDRESS + 8, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    };
    let tail = TestSection {
        flags: SHF_ALLOC,
        ..data_section(RAM_START_ADDRESS + 18, &[11, 12, 13, 14, 15, 16])
    };
    let overwrite = TestSection {
        flags: SHF_ALLOC,
        ..data_section(RAM_START_ADDRESS + 8, &[0; 8])
    };
    for sections in [
        vec![text_section(RAM_START_ADDRESS, &text), ro, tail],
        vec![
            text_section(RAM_START_ADDRESS, &text),
            TestSection {
                flags: SHF_ALLOC,
                ..data_section(RAM_START_ADDRESS + 8, &[1, 2, 3, 4, 5, 6, 7, 8])
            },
            overwrite,
        ],
    ] {
        let elf = build_elf64(&sections);
        let full = decode_elf_with_mode(&elf, &Profile::RV64I, DecodeMode::DataHoles)
            .expect("full decode");
        let (insts_only, end_only, entry_only) =
            decode_elf_instructions_with_mode(&elf, &Profile::RV64I, DecodeMode::DataHoles)
                .expect("instructions-only decode");
        let (insts_words, direct_words, end_words, entry_words) = decode_elf_words_with_mode(
            &elf,
            &Profile::RV64I,
            DecodeMode::DataHoles,
            RAM_START_ADDRESS,
        )
        .expect("direct word decode");
        assert_eq!(insts_only, full.instructions);
        assert_eq!(end_only, full.program_end);
        assert_eq!(entry_only, full.entry_address);
        assert_eq!(insts_words, full.instructions);
        assert_eq!(end_words, full.program_end);
        assert_eq!(entry_words, full.entry_address);
        assert_eq!(
            direct_words,
            ImageWords::image_words(&full, RAM_START_ADDRESS).expect("byte folding")
        );
    }
    let mixed = Rv64ProgramImage {
        memory_init: vec![
            (16, 1),
            (17, 2),
            (18, 3),
            (19, 4),
            (20, 5),
            (21, 6),
            (22, 7),
            (23, 8),
            (19, 0xff),
            (8, 0xaa),
            (16, 0),
        ],
        ..Rv64ProgramImage::default()
    };
    assert_eq!(
        ImageWords::image_words(&mixed, 8).expect("out-of-order overwrite"),
        vec![(0, 0xaa), (1, 0x0807_0605_ff03_0200)]
    );
}

fn addi_x1(imm: u32) -> [u8; 4] {
    (((imm & 0xfff) << 20) | (1 << 7) | 0x13).to_le_bytes()
}

// keep: (c) section span index preserves last-section-wins overlays, zero overwrites, NOBITS, and gaps
#[test]
fn section_span_index_handles_overlays_zero_overwrites_nobits_and_gaps() {
    let reference = |sections: &[(u64, &[u8])], range: Range<u64>| -> Vec<u8> {
        let mut bytes = BTreeMap::new();
        for &(start, data) in sections {
            for (offset, &byte) in data.iter().enumerate() {
                let _ = bytes.insert(start + offset as u64, byte);
            }
        }
        range
            .map(|addr| bytes.get(&addr).copied().unwrap_or(0))
            .collect()
    };

    let s0 = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let s1 = [0_u8; 4];
    let s2 = [21_u8, 22, 23, 24, 25, 26];
    let s3 = [31_u8, 32, 33, 34];
    let overlaid: [(u64, &[u8]); 4] = [(100, &s0), (104, &s1), (110, &s2), (120, &s3)];
    let mut index = SectionSpanIndex::new(&overlaid);
    for (range, expect_borrowed) in [
        (100..104, true),
        (104..108, true),
        (100..124, false),
        (112..116, true),
        (116..120, false),
    ] {
        let got = index.read_range(range.clone());
        assert_eq!(
            matches!(got, Cow::Borrowed(_)),
            expect_borrowed,
            "{range:?}"
        );
        assert_eq!(got.as_ref(), reference(&overlaid, range).as_slice());
    }

    let eclipsed: [(u64, &[u8]); 2] = [(104, &[0xaa; 4]), (100, &s0)];
    let mut eclipsed_index = SectionSpanIndex::new(&eclipsed);
    let got = eclipsed_index.read_range(100..112);
    assert!(matches!(got, Cow::Borrowed(_)));
    assert_eq!(got.as_ref(), s0.as_slice());

    let base = RAM_START_ADDRESS;
    let elf = build_elf64(&[
        text_section(base, &[addi_x1(1), addi_x1(2), addi_x1(3)].concat()),
        TestSection {
            flags: SHF_ALLOC,
            ..data_section(base + 4, &[0; 4])
        },
        text_section(base + 6, &[&[0_u8, 0][..], &addi_x1(4)].concat()),
        TestSection {
            flags: SHF_ALLOC,
            ..bss_section(base, 8)
        },
    ]);
    for mode in [DecodeMode::Strict, DecodeMode::DataHoles] {
        let image = decode_elf_with_mode(&elf, &Profile::RV64I, mode).expect("overlaid ELF");
        assert_eq!(rows(&image), [(0, Kind::ADDI), (8, Kind::ADDI)]);
        assert_eq!(image.instructions[0].row().operands.imm, 1);
        assert_eq!(image.instructions[1].row().operands.imm, 4);
    }

    let split_overlay = build_elf64(&[
        text_section(base, &addi_x1(0)),
        text_section(base + 2, &[0x70, 0x00]),
    ]);
    let image = decode_elf(&split_overlay, &Profile::RV64I).expect("partial instruction overlay");
    assert_eq!(rows(&image), [(0, Kind::ADDI)]);
    assert_eq!(image.instructions[0].row().operands.imm, 7);
}

// keep: (b) decoding many disjoint executable sections scales linearly without quadratic section scans
#[test]
fn disjoint_executable_sections_decode_linearly_with_parity() {
    let base = RAM_START_ADDRESS;
    for reversed in [false, true] {
        let mut visits_by_count = [0_usize; 2];
        for (slot, count) in [512_usize, 1024].into_iter().enumerate() {
            let payloads: Vec<[u8; 4]> = (0..count).map(|i| addi_x1(i as u32 & 0x7ff)).collect();
            let mut raw_sections: Vec<(u64, &[u8])> = payloads
                .iter()
                .enumerate()
                .map(|(i, bytes)| (base + 8 * i as u64, bytes.as_slice()))
                .collect();
            if reversed {
                raw_sections.reverse();
            }
            let mut index = SectionSpanIndex::new(&raw_sections);
            for (i, expected) in payloads.iter().enumerate() {
                let addr = base + 8 * i as u64;
                let got = index.read_range(addr..addr + 4);
                assert!(matches!(got, Cow::Borrowed(_)));
                assert_eq!(got.as_ref(), expected.as_slice());
            }
            visits_by_count[slot] = index.visits();
            assert_eq!(index.visits(), count);
        }
        assert_eq!(visits_by_count[1], visits_by_count[0] * 2);
    }

    let count = 1024_usize;
    for reversed in [false, true] {
        let mut sections: Vec<TestSection> = (0..count)
            .map(|i| text_section(base + 8 * i as u64, &addi_x1(i as u32 & 0x7ff)))
            .collect();
        if reversed {
            sections.reverse();
        }
        let elf = build_elf64(&sections);
        let full = decode_elf_with_mode(&elf, &Profile::RV64I, DecodeMode::Strict)
            .expect("1024 disjoint executable sections decode");
        assert_eq!(full.instructions.len(), count);
        for (i, inst) in full.instructions.iter().enumerate() {
            let row = inst.row();
            assert_eq!(row.address as u64, base + 8 * i as u64);
            assert_eq!(inst.kind(), Kind::ADDI);
            assert_eq!(row.operands.imm, (i & 0x7ff) as i128);
        }
        let (insts_words, direct_words, end_words, entry_words) =
            decode_elf_words_with_mode(&elf, &Profile::RV64I, DecodeMode::Strict, base)
                .expect("direct word decode");
        assert_eq!(insts_words, full.instructions);
        assert_eq!(end_words, full.program_end);
        assert_eq!(entry_words, full.entry_address);
        assert_eq!(
            direct_words,
            ImageWords::image_words(&full, base).expect("byte folding parity")
        );
    }
}

// keep: (b) panicking decode worker fails the whole decode instead of dropping instructions
#[test]
fn data_holes_worker_panic_fails_whole_decode() {
    let slots = [addi_x1(1), addi_x1(2), addi_x1(3), addi_x1(4)];
    let one_panic = decode_data_holes_parallel(&slots, RAM_START_ADDRESS, 2, |word, address| {
        assert!(address != RAM_START_ADDRESS + 8, "injected decoder panic");
        decode_instruction(word, address, false, &Profile::RV64I)
    });
    assert_malformed(one_panic, "ELF decode worker panicked");

    let both_panic = decode_data_holes_parallel(&slots, RAM_START_ADDRESS, 2, |word, address| {
        assert!(
            address != RAM_START_ADDRESS && address != RAM_START_ADDRESS + 8,
            "injected decoder panic"
        );
        decode_instruction(word, address, false, &Profile::RV64I)
    });
    assert_malformed(both_panic, "ELF decode worker panicked");
}

// keep: (b) DataHoles text section without a full slot near u64::MAX does not overflow
#[test]
fn data_holes_empty_slots_near_address_limit_does_not_overflow() {
    let elf = build_elf64(&[text_section(u64::MAX - 2, &[0x13])]);
    let image = decode_elf_with_mode(&elf, &Profile::RV64I, DecodeMode::DataHoles)
        .expect("short unaligned tail text section must not overflow");
    assert_eq!(image.instructions, []);
    assert_eq!(image.memory_init, vec![(u64::MAX - 2, 0x13)]);
    assert_eq!(image.program_end, u64::MAX - 1);
}

// keep: (b) thread spawn failure in DataHoles decode falls back inline without losing instructions
#[test]
fn data_holes_spawn_failure_falls_back_inline() {
    let slots = [addi_x1(1), addi_x1(2), addi_x1(3), addi_x1(4)];
    let expected = decode_data_holes_parallel(&slots, RAM_START_ADDRESS, 2, |word, address| {
        decode_instruction(word, address, false, &Profile::RV64I)
    })
    .expect("normal parallel decode");
    let policies: [fn(usize) -> bool; 2] = [|idx| idx == 0, |_| false];
    for allow in policies {
        let got = decode_data_holes_with_spawn(
            &slots,
            RAM_START_ADDRESS,
            2,
            |word, address| decode_instruction(word, address, false, &Profile::RV64I),
            allow,
        )
        .expect("spawn fallback decode");
        assert_eq!(got, expected);
    }
}

// keep: (b) overlap scan drains all scoped workers on mixed error and panic without unwinding
#[test]
fn overlap_scan_drains_siblings_on_error_and_panic() {
    let insts: Vec<SourceInstruction> = (0..4_u64)
        .map(|i| {
            decode_instruction(
                u32::from_le_bytes(addi_x1(i as u32)),
                RAM_START_ADDRESS + 4 * i,
                false,
                &Profile::RV64I,
            )
            .expect("decode addi")
        })
        .collect();
    let seen = AtomicUsize::new(0);
    let mixed = catch_unwind(AssertUnwindSafe(|| {
        check_writable_overlap_parallel(&insts, 2, |chunk| {
            let _ = seen.fetch_add(1, Ordering::AcqRel);
            let first = chunk[0].row().address as u64;
            assert_ne!(first, RAM_START_ADDRESS + 8, "injected overlap panic");
            Err(ProgramError::MalformedImage("injected overlap error"))
        })
    }))
    .expect("mixed error and panic must not unwind");
    assert_eq!(seen.load(Ordering::Acquire), 2);
    assert_malformed(mixed, "overlap check worker panicked");

    let seen_both = AtomicUsize::new(0);
    let both = catch_unwind(AssertUnwindSafe(|| {
        check_writable_overlap_parallel(&insts, 2, |chunk| {
            let _ = seen_both.fetch_add(1, Ordering::AcqRel);
            assert_eq!(chunk.len(), 0, "injected double overlap panic");
            Ok(())
        })
    }))
    .expect("double panic must not unwind");
    assert_eq!(seen_both.load(Ordering::Acquire), 2);
    assert_malformed(both, "overlap check worker panicked");
}
