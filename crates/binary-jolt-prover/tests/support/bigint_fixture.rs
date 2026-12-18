use binary_jolt_arith::integer::bigint::BigintInput;
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_verifier::admission::descriptor::{rows, RegistrationDescriptor};
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::bitz::plan::IntegerClass;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use num_bigint::BigUint;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::asm;
use super::binary_fixture::{binary_word, prepare_elf_configured_with_scheme, Prepared};

pub fn configuration(keccak: bool) -> Configuration {
    let bigint = Configuration::RV64I.with(Addon::Xbigint);
    if keccak {
        bigint.with(Addon::Xkeccak)
    } else {
        bigint
    }
}

pub fn descriptor() -> RegistrationDescriptor {
    descriptor_for(false)
}

pub fn descriptor_for(keccak: bool) -> RegistrationDescriptor {
    descriptor_with_configuration(configuration(keccak))
}

pub fn descriptor_with_configuration(configuration: Configuration) -> RegistrationDescriptor {
    rows::fixture(configuration, 1).unwrap()
}

/// The M block an M configuration emits after the calls.
#[derive(Clone, Copy)]
pub enum MBlock<'a> {
    /// The multiply, then these words before its output store.
    Run(&'a [u32]),
    /// A jump past the multiply, so the trace executes no M instruction.
    Skip,
}

#[derive(Clone, Copy)]
pub enum Call {
    MulMod(usize, [u64; 4], [u64; 4]),
    InvMod(usize, [u64; 4]),
    Keccak,
}

fn address(words: &mut Vec<u32>, register: u8, address: u64) {
    let pc = RAM_START_ADDRESS + 4 * words.len() as u64;
    let delta = (address as i64 - pc as i64) as i32;
    let high = (delta + 0x800) >> 12;
    words.extend([
        asm::auipc(register, high),
        asm::addi(register, register, delta - (high << 12)),
    ]);
}

pub fn trace(log_t: u8, admission: &Admission) -> Prepared<WhirBits> {
    trace_calls(log_t, &[], false, admission)
}

pub fn trace_calls(
    log_t: u8,
    calls: &[Call],
    keccak: bool,
    admission: &Admission,
) -> Prepared<WhirBits> {
    trace_configured_calls(log_t, calls, configuration(keccak), admission)
}

pub fn trace_configured_calls(
    log_t: u8,
    calls: &[Call],
    configuration: Configuration,
    admission: &Admission,
) -> Prepared<WhirBits> {
    trace_configured_calls_with_m(log_t, calls, configuration, MBlock::Run(&[]), admission)
}

/// Like [`trace_configured_calls`], with `m` choosing the M block, so an M
/// layout can carry late members or no M record at all. Without M there is no
/// multiply and `m` is not emitted.
pub fn trace_configured_calls_with_m(
    log_t: u8,
    calls: &[Call],
    configuration: Configuration,
    m: MBlock<'_>,
    admission: &Admission,
) -> Prepared<WhirBits> {
    trace_calls_impl(log_t, calls, configuration, m, None, admission)
}

pub fn trace_repeated_call(
    log_t: u8,
    call: Call,
    repetitions: u64,
    admission: &Admission,
) -> Prepared<WhirBits> {
    trace_calls_impl(
        log_t,
        &[call],
        configuration(false),
        MBlock::Skip,
        Some(repetitions),
        admission,
    )
}

fn trace_calls_impl(
    log_t: u8,
    calls: &[Call],
    configuration: Configuration,
    m: MBlock<'_>,
    repetitions: Option<u64>,
    admission: &Admission,
) -> Prepared<WhirBits> {
    let memory = MemoryConfig {
        max_input_size: (64 * calls.len() as u64).max(256),
        max_output_size: if configuration.m() { 40 } else { 32 },
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    };
    let layout = MemoryLayout::try_new(&memory).unwrap();
    let mut words = Vec::new();
    let mut input = Vec::new();
    address(&mut words, 12, layout.output_start);
    let loop_start = repetitions.map(|count| {
        let count = i32::try_from(count).unwrap();
        let high = (count + 0x800) >> 12;
        words.extend([asm::lui(8, high), asm::addi(8, 8, count - (high << 12))]);
        words.len()
    });
    for call in calls {
        let first = layout.input_start + input.len() as u64;
        address(&mut words, 10, first);
        words.push(asm::addi(11, 10, 32));
        match call {
            Call::MulMod(slot, left, right) => {
                input.extend(left.iter().chain(right).flat_map(|word| word.to_le_bytes()));
                words.push(BigintFlavour::from_slot(*slot, false).unwrap().word());
            }
            Call::InvMod(slot, denominator) => {
                input.extend(denominator.iter().flat_map(|word| word.to_le_bytes()));
                words.push(asm::addi(11, 12, 0));
                words.push(BigintFlavour::from_slot(*slot, true).unwrap().word());
            }
            Call::Keccak => {
                input.resize(input.len() + 64, 0);
                words.push(KeccakCall::Sha3_256_64.word());
            }
        }
    }
    if let Some(start) = loop_start {
        words.push(asm::addi(8, 8, -1));
        let back = -4 * i32::try_from(words.len() - start).unwrap();
        words.push(asm::bne(8, 0, back));
    }
    assert!(input.len() as u64 <= memory.max_input_size);
    if configuration.m() {
        words.extend([asm::addi(5, 0, 7), asm::addi(6, 0, 13)]);
        if let MBlock::Skip = m {
            words.push(asm::jal(0, 8));
        }
        words.push(binary_word(0x33, 1, 0, 7, 5, 6));
        if let MBlock::Run(m_words) = m {
            words.extend_from_slice(m_words);
        }
        words.push(asm::sd(12, 7, 32));
    }
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    prepare_elf_configured_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Public,
        &input,
        (),
        memory,
        Some(log_t),
        admission,
    )
}

pub fn encode(a: &BigUint, b: &BigUint) -> [u64; 21] {
    IntegerClass::secp256k1_mulmod()
        .encode(BigintInput::MulMod { a, b })
        .unwrap()
        .logical_words()
        .try_into()
        .unwrap()
}
