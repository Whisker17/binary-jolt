use std::ops::Range;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_prover::test_programs::asm;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const ETH_BLOCK_CYCLES: usize = 64;
const DENSE_BLOCK_CYCLES: usize = 128;

pub(crate) fn ethereum_integer_counts(log_t: u8) -> [u64; MOpcode::ALL.len()] {
    let mut counts = [0; MOpcode::ALL.len()];
    let blocks = ((1_u64 << log_t) / ETH_BLOCK_CYCLES as u64) - 1;
    for opcode in [MOpcode::MUL, MOpcode::MULHU, MOpcode::DIV] {
        counts[opcode as usize] = blocks;
    }
    counts
}

pub(super) struct Ethereum {
    blocks: usize,
    pub(super) log_ram: u8,
    pub(super) log_image: u8,
}

impl Ethereum {
    pub(super) fn at(log_t: u8) -> Self {
        let (log_blocks, log_ram, log_image) = match log_t {
            18 => (5, 18, 16),
            20 => (7, 20, 18),
            // The committed RV64IM benchmark caps RAM at 2^20 words. Keep
            // the high store band clear of the image and stack canary.
            _ => (12, 20, 18),
        };
        Self {
            blocks: 1 << log_blocks,
            log_ram,
            log_image,
        }
    }

    fn image_bytes(&self) -> usize {
        8 << self.log_image
    }

    fn region_bytes(&self) -> u64 {
        2 << self.log_ram
    }
}

pub(super) fn ethereum_memory(log_t: u8) -> MemoryConfig {
    let geometry = Ethereum::at(log_t);
    MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 1 << 16,
        heap_size: 3 * geometry.region_bytes() - geometry.image_bytes() as u64,
        program_size: None,
    }
}

pub(super) fn ethereum_elf(log_t: u8) -> Vec<u8> {
    let geometry = Ethereum::at(log_t);
    let passes = (1_usize << log_t) / (geometry.blocks * ETH_BLOCK_CYCLES);
    let high_base = 2 * geometry.region_bytes();
    let image_read_base = geometry.image_bytes() / 2;
    let mut words = vec![
        asm::auipc(5, (high_base >> 12) as i32),
        asm::auipc(16, (image_read_base >> 12) as i32),
        asm::addi(16, 16, -4),
        asm::auipc(17, 0),
        asm::addi(17, 17, (4 * (ETH_BLOCK_CYCLES - 3)) as i32),
        asm::addi(2, 0, -23),
        asm::addi(4, 0, 37),
        asm::addi(31, 0, passes as i32),
    ];
    mix_to(&mut words, ETH_BLOCK_CYCLES, 1);

    // The last pass stops one block early. The prologue replaces that block.
    for block in 0..geometry.blocks {
        ethereum_block(&mut words, &geometry, block);
    }
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    append_image(
        elf,
        (4 * words.len()).next_multiple_of(8),
        geometry.image_bytes(),
    )
}

fn ethereum_block(words: &mut Vec<u32>, geometry: &Ethereum, block: usize) {
    let end = words.len() + ETH_BLOCK_CYCLES;
    let salt = (block % 1023 + 1) as i32;
    let ram_shift = 64 - (i32::from(geometry.log_ram) + 1);
    let image_shift = 64 - (i32::from(geometry.log_image) + 2);

    // Stride over 256-byte regions in the high RAM band. The odd multiplier
    // visits each region before repeating, then the reads see the prior stores.
    words.extend([
        asm::addi(6, 6, 7 * 256),
        asm::slli(6, 6, ram_shift),
        asm::srli(6, 6, ram_shift),
        asm::add(7, 5, 6),
        asm::slli(15, 6, image_shift),
        asm::srli(15, 15, image_shift),
        asm::andi(20, 2, 248),
        asm::or(15, 15, 20),
        asm::add(15, 16, 15),
        asm::ld(9, 15, 0),
        asm::xor(2, 2, 9),
    ]);
    for offset in [0, 8, 64, 128, 192, 200] {
        words.extend([
            asm::ld(9, 7, offset),
            asm::xor(9, 9, 2),
            asm::sd(7, 9, offset),
            asm::add(2, 2, 9),
        ]);
    }
    words.extend([
        asm::ori(4, 4, 1),
        m(0, 10, 2, 4),  // MUL
        m(3, 11, 10, 4), // MULHU
        m(4, 12, 10, 4), // DIV
        asm::add(2, 11, 12),
    ]);

    if block + 2 == geometry.blocks {
        mix_to(words, end - 2, salt);
        words.extend([
            asm::addi(31, 31, -1),
            asm::bne(31, 0, 8),
            asm::jolt_success(),
        ]);
    } else if block + 1 == geometry.blocks {
        mix_to(words, end - 1, salt);
        words.push(asm::jalr(0, 17, 0));
    } else {
        mix_to(words, end - 4, salt);
        // Both arms execute three instructions including the branch.
        words.extend([
            asm::andi(19, 2, 1),
            asm::beq(19, 0, 12),
            asm::xori(2, 2, salt),
            asm::jal(0, 12),
            asm::xori(2, 2, -salt),
            asm::jal(0, 4),
        ]);
    }
}

pub(super) fn dense_m_elf(log_t: u8) -> Vec<u8> {
    let mut words = vec![asm::addi(2, 0, -23), asm::addi(4, 0, 37)];
    let log_blocks = i32::from(log_t) - DENSE_BLOCK_CYCLES.ilog2() as i32;
    words.extend([
        asm::addi(31, 0, 1),
        asm::slli(31, 31, log_blocks),
        asm::addi(31, 31, -1),
    ]);
    mix_to(&mut words, DENSE_BLOCK_CYCLES, 1);
    for (round, opcode) in [0, 1, 3, 4, 6].into_iter().enumerate() {
        words.extend([asm::ori(4, 4, 1), m(opcode, 8, 2, 4), asm::xor(2, 2, 8)]);
        mix_to(
            &mut words,
            DENSE_BLOCK_CYCLES + 24 * (round + 1),
            1 + round as i32,
        );
    }
    mix_to(&mut words, 2 * DENSE_BLOCK_CYCLES - 2, 7);
    words.extend([
        asm::addi(31, 31, -1),
        asm::bne(31, 0, -4 * (DENSE_BLOCK_CYCLES as i32 - 1)),
        asm::jolt_success(),
    ]);
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

fn mix_to(words: &mut Vec<u32>, end: usize, salt: i32) {
    let mix = [
        asm::addi(2, 2, salt),
        asm::slli(14, 2, 13),
        asm::xor(2, 2, 14),
        asm::srli(14, 2, 7),
        asm::xor(2, 2, 14),
        asm::add(4, 4, 2),
        asm::ori(4, 4, 1),
    ];
    words.extend(mix.into_iter().cycle().take(end - words.len()));
}

fn m(funct3: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (1 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x33
}

/// Extends the test builder's five-entry section table with loaded data up
/// to the end of the initial RAM image. The data starts on a fresh RAM word.
fn append_image(mut elf: Vec<u8>, text_end: usize, image_bytes: usize) -> Vec<u8> {
    const ELF_SECTION_COUNT: Range<usize> = 60..62;
    const SECTION_HEADER_BYTES: u64 = 64;
    let data_offset = elf.len() as u64 + SECTION_HEADER_BYTES;
    let data_bytes = image_bytes - text_end;
    drop(elf.splice(ELF_SECTION_COUNT, 6_u16.to_le_bytes()));
    elf.extend(0_u32.to_le_bytes()); // No section name.
    elf.extend(1_u32.to_le_bytes()); // SHT_PROGBITS
    elf.extend(3_u64.to_le_bytes()); // SHF_ALLOC | SHF_WRITE
    elf.extend((RAM_START_ADDRESS + text_end as u64).to_le_bytes());
    elf.extend(data_offset.to_le_bytes());
    elf.extend((data_bytes as u64).to_le_bytes());
    elf.extend([0; 8]); // No link or info.
    elf.extend(8_u64.to_le_bytes()); // Alignment.
    elf.extend(0_u64.to_le_bytes()); // Entries have no fixed width.
    elf.extend(
        (0..data_bytes / 8)
            .flat_map(|word| (1 | (word as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).to_le_bytes()),
    );
    elf
}
