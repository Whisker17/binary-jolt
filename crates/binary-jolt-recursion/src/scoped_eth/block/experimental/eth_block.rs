use jolt_riscv::JOLT_SUCCESS_WORD;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

pub fn partition_elf(wide_output: bool) -> Vec<u8> {
    // The retained guest's .text from tests/fixtures/eth_scoped.S.
    // A 128-byte output expands the padded I/O region from 32 bytes to 256 bytes.
    let (advice_pc_offset, output_pc_offset) = if wide_output {
        (0xf002_8293, 0xd042_8293)
    } else {
        (0xfe02_8293, 0xde42_8293)
    };
    let mut text = vec![
        0x0000_0297,
        advice_pc_offset,
        0x0002_b283,
        0x0020_0313,
        0x0070_0393,
        0x0273_03b3,
        0x1e02_8663,
        0x0050_0713,
        0x0a73_17b3,
        0xc0e3_080b,
        0x0000_0517,
        0x3d85_0513,
        0x1005_0593,
        0x2005_0613,
        0x3005_0993,
        0x0065_3023,
        0x0075_b023,
        0xc400_000b,
        0xc200_200b,
    ];
    text.extend(std::iter::repeat_n(0x0000_0013, 43));
    text.extend([0x0079_b3a3, 0x0079_b383]);
    text.extend(std::iter::repeat_n(0x0000_0013, 64));
    text.extend([0xc200_300b, 0x0000_0297, output_pc_offset, 0x0072_b023]);
    if wide_output {
        text.push(0x0672_8fa3); // sb x7, 127(x5)
    }
    text.push(JOLT_SUCCESS_WORD);
    build_elf64(&text, &[], StrtabOrder::GnuLd)
}
