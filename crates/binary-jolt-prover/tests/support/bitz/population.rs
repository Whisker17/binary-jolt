//! One guest that mixes integer records, Keccak calls and the binary families.
use binary_jolt_arith::{bytecode::Mode, integer::MOpcode, Configuration, KeccakCall, Variant};
use binary_jolt_isa::PortCall;
use binary_jolt_prover::{
    plane::{BinaryJoltWitness, CycleReader, DigitWord, WitnessTraceRef},
    test_programs::asm,
};
use binary_jolt_verifier::program::ProgramMode;
use sha3::{Digest, Keccak256, Sha3_256};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{
    fixture::{binary_word, guest_words, prepare_elf_padded_with_scheme},
    fixture_admission,
    guest::{finish, immediate, instruction, isa},
    Prepared,
};

#[derive(Clone, Copy)]
pub struct Population<'a> {
    pub configuration: Configuration,
    pub mode: ProgramMode,
    pub integers: &'a [(MOpcode, usize)],
    pub calls: usize,
    pub flavour: KeccakCall,
    pub log_t: u8,
    /// Operands other than 3 and 5, with a discarded `x0` result before each record.
    pub operands: Option<(u64, u64)>,
}

impl<'a> Population<'a> {
    /// One MULW record, with one Keccak call when the configuration has the port.
    pub fn new(configuration: Configuration, mode: ProgramMode) -> Self {
        Self {
            configuration,
            mode,
            integers: &[(MOpcode::MULW, 1)],
            calls: usize::from(configuration.xkeccak()),
            flavour: KeccakCall::KeccakF,
            log_t: 12,
            operands: None,
        }
    }

    /// `integers` without Keccak calls, at a small trace.
    pub fn integers(
        configuration: Configuration,
        mode: ProgramMode,
        integers: &'a [(MOpcode, usize)],
    ) -> Self {
        Self {
            integers,
            calls: 0,
            log_t: 7,
            ..Self::new(configuration, mode)
        }
    }

    pub fn prepare(&self) -> Prepared {
        let mut words = guest_words(self.configuration);
        words.truncate(words.len() - 1);
        words.retain(|word| {
            *word != binary_word(0x33, 1, 0, 10, 2, 4)
                && *word != binary_word(0x33, 1, 4, 11, 10, 2)
        });
        let mut expected = 0u64;
        words.push(asm::addi(25, 0, 0));
        if let Some((lhs, rhs)) = self.operands {
            immediate(&mut words, 2, lhs);
            immediate(&mut words, 4, rhs);
        }
        let (lhs, rhs) = self.operands.unwrap_or((3, 5));
        for &(opcode, count) in self.integers {
            for _ in 0..count {
                if self.operands.is_some() {
                    words.push(instruction(opcode, 0));
                }
                words.extend([instruction(opcode, 9), asm::add(25, 25, 9)]);
            }
            expected = expected.wrapping_add(isa(opcode, lhs, rhs).wrapping_mul(count as u64));
        }
        if self.configuration.zicclsm() {
            words.push(asm::add(25, 25, 19));
            expected = expected.wrapping_add(7);
        }
        for _ in 0..self.calls {
            expected = expected.wrapping_add(self.call(&mut words));
        }
        finish(&mut words, 25);
        let prepared = prepare_elf_padded_with_scheme(
            &build_elf64(&words, &[], StrtabOrder::GnuLd),
            self.configuration,
            self.mode,
            &[],
            (),
            Some(self.log_t),
            &fixture_admission(self.configuration, self.mode),
        );
        assert_eq!(prepared.statement.device.outputs, expected.to_le_bytes());
        assert_eq!(advice_counts(&prepared.witness)[3], self.calls);
        prepared
    }

    /// Adds one call on a zero state to the sum in `x25`, and returns the lane it adds.
    fn call(&self, words: &mut Vec<u32>) -> u64 {
        words.extend([
            asm::addi(10, 0, 1),
            asm::slli(10, 10, 31),
            asm::addi(10, 10, 1024),
            asm::addi(10, 10, 1024),
            asm::addi(10, 10, 1024),
            asm::addi(10, 10, 1024),
            asm::addi(11, 10, 256),
            asm::addi(12, 10, 512),
        ]);
        words.extend((0..25).map(|lane| asm::sd(10, 0, lane * 8)));
        words.push(self.flavour.word());
        let lane = |digest: &[u8]| u64::from_le_bytes(digest[..8].try_into().unwrap());
        let (output, value) = match self.flavour {
            KeccakCall::KeccakF | KeccakCall::KeccakFXor => (10, 0xf125_8f79_40e1_dde7),
            KeccakCall::Sha3_256_64 => (12, lane(&Sha3_256::digest([0u8; 64]))),
            KeccakCall::Keccak256_64 => (12, lane(&Keccak256::digest([0u8; 64]))),
        };
        words.extend([asm::ld(8, output, 0), asm::add(25, 25, 8)]);
        value
    }
}

/// Three MULW records on a program with every configuration but Xbigint.
pub fn default_gate_fixture() -> Prepared {
    Population::integers(
        Configuration::ALL_ON,
        ProgramMode::Public,
        &[(MOpcode::MULW, 3)],
    )
    .prepare()
}

/// Advised M, Zbc, Xgf128, Keccak and bigint cycles.
pub fn advice_counts(witness: &BinaryJoltWitness) -> [usize; 5] {
    fn count<D: DigitWord>(reader: CycleReader<'_, D>, cycles: usize) -> [usize; 5] {
        let mut counts = [0; 5];
        for fetched in (0..cycles).map(|cycle| reader.parts(cycle).unwrap().fetched) {
            if fetched.variant != Some(Variant::ADVICE) {
                continue;
            }
            let family = match fetched.mode {
                Some(Mode::Mul(_)) if fetched.rd != 0 => 0,
                Some(Mode::Cl(_)) => 1,
                Some(Mode::Gf(_)) => 2,
                None => match PortCall::from_advice_code(u32::try_from(fetched.imm).unwrap()) {
                    Some(PortCall::Keccak(_)) => 3,
                    Some(PortCall::Bigint(_)) => 4,
                    None => continue,
                },
                Some(Mode::Mul(_)) => continue,
            };
            counts[family] += 1;
        }
        counts
    }
    let cycles = witness.cycle_count();
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => count(trace.reader(), cycles),
        WitnessTraceRef::Wide(trace) => count(trace.reader(), cycles),
    }
}
