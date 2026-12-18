//! A generated loop of 8-, 4- and 2-byte loads and stores whose iteration count is
//! the public input. Each iteration loads a doubleword, a word and a halfword,
//! folds them into an accumulator, and stores the accumulator at the three widths
//! into a region the loads do not read. After the loop it reloads the three stores
//! with the same access style and outputs their sum with the accumulator.

use crate::asm;
use binary_jolt_isa::INSTRUCTION_BYTES;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use std::error::Error;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// Bytes the set-up copies from the input to `DATA`; the iteration count follows.
const SEED: [u8; 64] = {
    let mut seed = [0; 64];
    let mut i = 0;
    while i < 64 {
        seed[i] = (0x81 + 37 * i) as u8;
        i += 1;
    }
    seed
};
const DATA: u64 = RAM_START_ADDRESS + 0x1000;
const BASE: u8 = 5;
const INPUT: u8 = 6;
const TEMPORARY: u8 = 7;
const ACCUMULATOR: u8 = 13;
const COUNTER: u8 = 20;
const BYTE: u8 = 28;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Each access straddles an eight-byte word boundary.
    Straddling,
    /// Each access is aligned to its width.
    Aligned,
    /// The straddling offsets, each access written as the byte sequence a
    /// strict-alignment compiler emits.
    Bytes,
}

/// Byte offsets from `DATA` of the doubleword, word and halfword loads, then stores.
struct Offsets {
    loads: [i32; 3],
    stores: [i32; 3],
}

impl Access {
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "straddle-loop" => Some(Self::Straddling),
            "aligned-loop" => Some(Self::Aligned),
            "byte-loop" => Some(Self::Bytes),
            _ => None,
        }
    }

    fn offsets(self) -> Offsets {
        match self {
            Self::Straddling | Self::Bytes => Offsets {
                loads: [3, 14, 23],
                stores: [35, 46, 55],
            },
            Self::Aligned => Offsets {
                loads: [0, 12, 22],
                stores: [32, 44, 54],
            },
        }
    }

    pub fn config() -> MemoryConfig {
        MemoryConfig {
            max_input_size: 72,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 0x2000,
            program_size: Some(0),
        }
    }

    pub fn input(count: u32) -> Vec<u8> {
        let mut input = SEED.to_vec();
        input.extend(u64::from(count).to_le_bytes());
        input
    }

    /// The output of `count` iterations, computed natively.
    pub fn output(self, count: u32) -> [u8; 8] {
        let [doubleword, word, half] = self.offsets().loads.map(|offset| offset as usize);
        let read = |offset: usize, width: usize| {
            let mut bytes = [0; 8];
            bytes[..width].copy_from_slice(&SEED[offset..offset + width]);
            u64::from_le_bytes(bytes)
        };
        let doubleword = read(doubleword, 8);
        let word = read(word, 4) as u32 as i32 as u64;
        let half = read(half, 2) as u16 as i16 as u64;
        let mut accumulator = 0_u64;
        for _ in 0..count {
            accumulator = (accumulator.wrapping_add(doubleword) ^ word).wrapping_add(half);
        }
        accumulator
            .wrapping_add(accumulator)
            .wrapping_add(accumulator as u32 as i32 as u64)
            .wrapping_add(accumulator as u16 as i16 as u64)
            .to_le_bytes()
    }

    /// Source instructions of one loop iteration, its backward branch included.
    pub fn iteration_instructions(self) -> usize {
        let mut words = Vec::new();
        self.body(&mut words);
        words.len() + 1
    }

    pub fn elf(self) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        let memory = MemoryLayout::try_new(&Self::config())?;
        let mut words = Vec::new();
        load_address(&mut words, BASE, DATA);
        load_address(&mut words, INPUT, memory.input_start);
        for offset in (0..64).step_by(8) {
            words.extend([
                asm::ld(TEMPORARY, INPUT, offset),
                asm::sd(BASE, TEMPORARY, offset),
            ]);
        }
        words.extend([asm::ld(COUNTER, INPUT, 64), asm::addi(ACCUMULATOR, 0, 0)]);
        let start = words.len();
        self.body(&mut words);
        let back = INSTRUCTION_BYTES as i32 * (start as i32 - words.len() as i32);
        words.push(asm::bne(COUNTER, 0, back));
        let [doubleword, word, half] = self.offsets().stores;
        self.load(&mut words, 8, 10, doubleword);
        self.load(&mut words, 4, 11, word);
        self.load(&mut words, 2, 12, half);
        words.extend([
            asm::add(10, 10, ACCUMULATOR),
            asm::add(10, 10, 11),
            asm::add(10, 10, 12),
        ]);
        load_address(&mut words, INPUT, memory.output_start);
        words.push(asm::sd(INPUT, 10, 0));
        words.push(asm::jolt_success());
        Ok(build_elf64(&words, &[], StrtabOrder::GnuLd))
    }

    /// One iteration up to, and excluding, the backward branch.
    fn body(self, words: &mut Vec<u32>) {
        let Offsets { loads, stores } = self.offsets();
        for ((width, rd), offset) in [8, 4, 2].into_iter().zip([10, 11, 12]).zip(loads) {
            self.load(words, width, rd, offset);
        }
        words.extend([
            asm::add(ACCUMULATOR, ACCUMULATOR, 10),
            asm::xor(ACCUMULATOR, ACCUMULATOR, 11),
            asm::add(ACCUMULATOR, ACCUMULATOR, 12),
        ]);
        for (width, offset) in [8, 4, 2].into_iter().zip(stores) {
            self.store(words, width, offset);
        }
        words.push(asm::addi(COUNTER, COUNTER, -1));
    }

    /// A sign-extending load of `width` bytes at `DATA + offset` into `rd`.
    fn load(self, words: &mut Vec<u32>, width: i32, rd: u8, offset: i32) {
        if self != Self::Bytes {
            words.push(match width {
                8 => asm::ld(rd, BASE, offset),
                4 => asm::lw(rd, BASE, offset),
                _ => asm::lh(rd, BASE, offset),
            });
            return;
        }
        words.push(asm::lbu(rd, BASE, offset));
        for byte in 1..width {
            let load: fn(u8, u8, i32) -> u32 = if byte == width - 1 && width < 8 {
                asm::lb
            } else {
                asm::lbu
            };
            words.extend([
                load(BYTE, BASE, offset + byte),
                asm::slli(BYTE, BYTE, 8 * byte),
                asm::or(rd, rd, BYTE),
            ]);
        }
    }

    /// A store of the accumulator's low `width` bytes at `DATA + offset`.
    fn store(self, words: &mut Vec<u32>, width: i32, offset: i32) {
        if self != Self::Bytes {
            words.push(match width {
                8 => asm::sd(BASE, ACCUMULATOR, offset),
                4 => asm::sw(BASE, ACCUMULATOR, offset),
                _ => asm::sh(BASE, ACCUMULATOR, offset),
            });
            return;
        }
        words.push(asm::sb(BASE, ACCUMULATOR, offset));
        for byte in 1..width {
            words.extend([
                asm::srli(BYTE, ACCUMULATOR, 8 * byte),
                asm::sb(BASE, BYTE, offset + byte),
            ]);
        }
    }
}

/// `x[rd] = address` for an address below `2^32`.
fn load_address(words: &mut Vec<u32>, rd: u8, address: u64) {
    let upper = (address + 0x800) & !0xfff;
    words.extend([
        asm::lui(rd, (upper as u32 as i32) >> 12),
        asm::slli(rd, rd, 32),
        asm::srli(rd, rd, 32),
        asm::addi(rd, rd, (address as i64 - upper as i64) as i32),
    ]);
}
