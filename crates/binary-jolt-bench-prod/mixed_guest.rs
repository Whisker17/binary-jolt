use std::{
    fs,
    io::{Error, Result},
    path::Path,
};

#[path = "../binary-jolt-arith/tests/suite/common/asm.rs"]
#[expect(
    dead_code,
    reason = "the shared assembler also encodes instructions this guest omits"
)]
mod asm;

pub(super) fn write_template(out_dir: &Path) -> Result<()> {
    let encode = |opcode: u32, funct7: u32, funct3: u32, rd: u32, rs1: u32, rs2: u32| {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    };
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, 3),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, 5),
        asm::addi(5, 0, 2),
        asm::addi(6, 0, 7),
        asm::addi(7, 0, 4),
        encode(0x33, 5, 1, 12, 2, 4),
        encode(0x33, 5, 3, 13, 2, 4),
        encode(0x33, 5, 2, 14, 2, 4),
        encode(0x33, 5, 1, 0, 2, 4),
        encode(0xb, 0x60, 0, 8, 2, 4),
        encode(0xb, 0x60, 1, 8, 2, 4),
        encode(0xb, 0x60, 2, 8, 2, 4),
        encode(0x3b, 1, 0, 25, 2, 4),
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(10, 10, 1024),
        asm::addi(10, 10, 1024),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::sd(11, 25, 7),
        asm::ld(19, 11, 7),
    ];
    for lane in 0..25 {
        words.push(asm::sd(10, 0, lane * 8));
    }
    words.extend([0xc200_000b, asm::ld(8, 10, 0), asm::add(25, 25, 8)]);
    words.push(asm::addi(9, 0, 0));
    let iteration_offset = 64 + words.len() * 4;
    for _ in 0..4 {
        words.extend([asm::slli(9, 9, 8), asm::addi(9, 9, 0)]);
    }
    words.extend([
        asm::addi(9, 9, -1),
        asm::bne(9, 0, -4),
        asm::sd(20, 25, -16),
        asm::jolt_success(),
    ]);

    // The round-1 GNU-order ELF layout reserves .text immediately after its header.
    let mut elf = *include_bytes!("mixed_layout.elf");
    let instructions = elf
        .get_mut(64..328)
        .ok_or_else(|| Error::other("mixed guest ELF layout is missing .text"))?;
    let (slots, _) = instructions.as_chunks_mut::<4>();
    if slots.len() != words.len() {
        return Err(Error::other(
            "mixed guest instructions do not fit the ELF layout",
        ));
    }
    for (slot, word) in slots.iter_mut().zip(words) {
        *slot = word.to_le_bytes();
    }
    fs::write(out_dir.join("mixed.elf"), elf)?;
    fs::write(
        out_dir.join("mixed_offset.rs"),
        iteration_offset.to_string(),
    )
}
