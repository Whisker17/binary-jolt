use binary_jolt_arith::{KeccakCall, KeccakCallExt};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{asm, published};

pub const BUFFER_OFFSET: u64 = 12_288;

pub struct Case {
    pub state: [u64; 25],
    pub message: [u64; 17],
    pub input: [u64; 25],
    pub output: [u64; 25],
}

pub fn cases(flavour: KeccakCall) -> [Case; 2] {
    let states = published::published_states();
    std::array::from_fn(|case| {
        let mut message = [0; 17];
        let mut state = states[case][0];
        let (input, output) = match flavour {
            KeccakCall::KeccakF => (state, states[case][24]),
            KeccakCall::KeccakFXor => {
                for (lane, word) in message.iter_mut().enumerate() {
                    *word = u64::from_le_bytes(std::array::from_fn(|byte| (8 * lane + byte) as u8));
                    state[lane] ^= *word;
                }
                (states[case][0], states[case][24])
            }
            KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64 => {
                let bytes = published::message(case != 0);
                state = [0; 25];
                for (lane, bytes) in bytes.as_chunks::<8>().0.iter().enumerate() {
                    message[lane] = u64::from_le_bytes(*bytes);
                    state[lane] = message[lane];
                }
                state[8] = flavour.initialization_constant(8);
                state[16] = flavour.initialization_constant(16);
                (
                    state,
                    published::hash_state(flavour == KeccakCall::Sha3_256_64, case != 0),
                )
            }
        };
        Case {
            state,
            message,
            input,
            output,
        }
    })
}

fn store(words: &mut Vec<u32>, base: u8, offset: usize, value: u64) {
    let bytes = value.to_be_bytes();
    let start = bytes.iter().position(|&byte| byte != 0).unwrap_or(7);
    words.push(asm::addi(22, 0, i32::from(bytes[start])));
    for &byte in &bytes[start + 1..] {
        words.push(asm::slli(22, 22, 8));
        if byte != 0 {
            words.push(asm::addi(22, 22, i32::from(byte)));
        }
    }
    words.push(asm::sd(base, 22, offset as i32));
}

/// Both vectors run in one real guest, with disjoint input/output buffers.
pub fn guest(flavour: KeccakCall) -> Vec<u8> {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(18, 0, 1),
        asm::slli(18, 18, 31),
        asm::lui(19, 3),
        asm::add(18, 18, 19),
    ];
    for (index, case) in cases(flavour).iter().enumerate() {
        words.extend([
            asm::addi(10, 18, 1024 * index as i32),
            asm::addi(11, 10, 256),
            asm::addi(12, 10, 512),
        ]);
        match flavour {
            KeccakCall::KeccakF | KeccakCall::KeccakFXor => {
                for (lane, &word) in case.state.iter().enumerate() {
                    store(&mut words, 10, 8 * lane, word);
                }
                if flavour == KeccakCall::KeccakFXor {
                    for (lane, &word) in case.message.iter().enumerate() {
                        store(&mut words, 11, 8 * lane, word);
                    }
                }
            }
            KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64 => {
                for lane in 0..4 {
                    store(&mut words, 10, 8 * lane, case.message[lane]);
                    store(&mut words, 11, 8 * lane, case.message[lane + 4]);
                }
            }
        }
        words.push(match flavour {
            KeccakCall::KeccakF => 0xc200_000b,
            KeccakCall::KeccakFXor => 0xc200_100b,
            KeccakCall::Sha3_256_64 => 0xc200_200b,
            KeccakCall::Keccak256_64 => 0xc200_300b,
        });
    }
    words.push(asm::jolt_success());
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}
