use binary_jolt_arith::{
    family::binary::GfRecord, Addon, Configuration, CycleFacts, Mode, TraceExponent,
};
use binary_jolt_isa::{DecodeMode, GfPairWords};
use binary_jolt_prover::{
    error::BinaryJoltProverError, plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution, Program};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    hash_suite::HashSuite,
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use binary_jolt_prover::test_programs::asm;

pub const RUN: usize = 3;
pub const CONFIG: Configuration = Configuration::RV64I.with(Addon::Xgf128);

#[derive(Clone, Copy)]
enum Op {
    Mul = 0,
    Macc = 1,
    Horner = 2,
}

#[derive(Clone, Copy)]
pub struct Call {
    op: Op,
    pub rs1: u8,
    rs2: u8,
    rd: u8,
}

pub fn gf_word(flavour: u8, rd: u8, rs1: u8, rs2: u8) -> u32 {
    assert!(rd < 32 && rs1 < 32 && rs2 < 32);
    0xc000_000b
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (u32::from(flavour) << 12)
        | (u32::from(rd) << 7)
}

pub fn calls(count: usize) -> Vec<Call> {
    let aliases = [(2, 4, 30), (6, 6, 30), (2, 6, 2), (6, 4, 4), (6, 6, 6)];
    [Op::Mul, Op::Macc, Op::Horner]
        .into_iter()
        .flat_map(|op| aliases.map(|(rs1, rs2, rd)| Call { op, rs1, rs2, rd }))
        .chain([Call {
            op: Op::Macc,
            rs1: 8,
            rs2: 6,
            rd: 30,
        }])
        .cycle()
        .take(count)
        .collect()
}

fn prefix() -> [u32; 11] {
    [
        asm::addi(2, 0, 0),
        asm::addi(3, 0, 1),
        asm::slli(3, 3, 63),
        asm::addi(4, 0, 2),
        asm::addi(5, 0, 0),
        asm::addi(6, 0, -1),
        asm::addi(7, 0, -1),
        asm::addi(8, 0, 0),
        asm::addi(9, 0, 0),
        asm::addi(30, 0, 7),
        asm::addi(31, 0, 4),
    ]
}

// Multiply MSB first so the oracle reduces the accumulator, independently of the ISA multiplier.
fn product(a: u128, b: u128) -> u128 {
    let mut value = 0_u128;
    for bit in (0..128).rev() {
        let carry = value >> 127;
        value = (value << 1) ^ (carry * 0x87);
        if (b >> bit) & 1 != 0 {
            value ^= a;
        }
    }
    value
}

fn high(value: u128) -> u64 {
    (value >> 64) as u64
}

pub fn words(calls: &[Call]) -> Vec<u32> {
    let mut words = prefix().to_vec();
    // Consecutive writes cross warp and tile boundaries. Probe the last high limb of each run.
    for run in calls.chunks(RUN) {
        words.extend(
            run.iter()
                .map(|call| gf_word(call.op as u8, call.rd, call.rs1, call.rs2)),
        );
        words.push(asm::addi(20, run.last().unwrap().rd + 1, 0));
    }
    words.push(asm::jolt_success());
    words
}

pub fn elf(calls: &[Call]) -> Vec<u8> {
    build_elf64(&words(calls), &[], StrtabOrder::GnuLd)
}

pub fn program(elf: &[u8]) -> Program {
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    };
    preprocess_with_configuration(elf, memory, DecodeMode::Strict, CONFIG).unwrap()
}

pub struct Guest {
    pub pp: ProverPreprocessing<WhirBits>,
    pub statement: Statement,
    pub trace: Execution,
}

impl Guest {
    pub fn run(calls: &[Call], mode: ProgramMode, suite: HashSuite) -> Self {
        let elf = elf(calls);
        let program = program(&elf);
        let mode_bit = match mode {
            ProgramMode::Public => 1,
            ProgramMode::Committed => 2,
        };
        let row = rows::fixture_for(CONFIG, mode_bit, suite).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let pp = ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: mode,
                ..MachineConfig::default()
            },
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        )
        .unwrap();
        assert_eq!(pp.hash_suite(), suite);
        assert_eq!(pp.program().mode(), mode);
        let metadata = pp.program().metadata();
        let end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        let mut memory = program.memory_config;
        memory.program_size = Some(memory.program_size.unwrap().max((end - start) * 8));
        let output = trace_adapt(
            &elf,
            &[],
            &memory,
            DecodeMode::Strict,
            pp.bytecode(),
            &pp.image(),
            program.entry_pc,
        )
        .unwrap();
        let mut trace = output.trace;
        trace.log_K_ram = trace.log_K_ram.max((end - 1).bit_width() as u8);
        assert!(!output.device.panic);
        let statement = Statement {
            continuation: None,
            device: output.device,
        };
        let guest = Self {
            pp,
            statement,
            trace,
        };
        guest.check_execution(calls);
        guest
    }

    pub fn checked(&self, size: u8) -> CheckedInputs<'_, WhirBits> {
        CheckedInputs::of_header(
            &self.pp,
            &self.statement,
            TraceExponent::try_from(u64::from(self.trace.log_T())).unwrap(),
            self.trace.log_K_ram,
            &[size],
            self.trace.final_pc(),
        )
        .unwrap()
    }

    pub fn replay(&self, facts: &[CycleFacts]) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let checked = self.checked(0);
        BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            self.pp.shared_bytecode().clone(),
            facts,
            self.pp.initial_ram(&checked),
        )
    }

    pub fn witness(&self) -> BinaryJoltWitness {
        let checked = self.checked(0);
        BinaryJoltWitness::from_captured_facts(
            checked.layout().clone(),
            self.pp.shared_bytecode().clone(),
            &self.trace.facts,
            self.pp.initial_ram(&checked),
            &self.statement.device.memory_layout,
            &self.trace.ports,
            &self.trace.straddles,
            self.trace.precompile_records.clone(),
            Some(&self.trace.gf_pairs),
        )
        .unwrap()
    }

    fn check_execution(&self, calls: &[Call]) {
        let trace = &self.trace;
        let records = &trace.precompile_records.as_ref().unwrap().gf;
        assert_eq!(records.len(), calls.len());
        assert_eq!(trace.gf_pairs.len(), calls.len());
        assert_eq!(
            trace.source_rows,
            prefix().len() + calls.len() + calls.len().div_ceil(RUN)
        );
        let mut pairs = [0_u128; 32];
        pairs[2] = 1 << 127;
        pairs[4] = 2;
        pairs[6] = u128::MAX;
        pairs[30] = (4 << 64) | 7;
        for (i, &Call { op, rs1, rs2, rd }) in calls.iter().enumerate() {
            let cycle = prefix().len() + i + i / RUN;
            let fact = &trace.facts[cycle];
            let row = &self.pp.bytecode().rows()[fact.bytecode_index as usize];
            assert_eq!(
                row.pc,
                self.pp.program().metadata().entry_pc + 4 * cycle as u64
            );
            assert_eq!(fact.next_pc, row.pc + 4);
            assert_eq!((row.rs1, row.rs2, row.rd), (rs1, rs2, rd));
            assert!(row.pair);
            assert_eq!(row.mode, Some(Mode::Gf(op as u8)));
            let [r, s, old] = [rs1, rs2, rd].map(|base| pairs[usize::from(base)]);
            let (a, b, extra, addend) = match op {
                Op::Mul => (r, s, old, 0),
                Op::Macc => (r, s, old, old),
                Op::Horner => (old, r, s, s),
            };
            let p = product(a, b);
            let new = p ^ addend;
            let record =
                GfRecord::from_product(cycle as u64, op as u8, [a, b], high(extra), p).unwrap();
            assert_eq!(records[i], record);
            assert_eq!(records[i].high_increment(), high(old ^ new));
            assert_eq!(
                [
                    fact.rs1_value,
                    fact.rs2_value,
                    fact.rd_pre_value,
                    fact.rd_post_value
                ],
                [r, s, old, new].map(|v| v as u64)
            );
            assert_eq!(
                trace.gf_pairs[i],
                GfPairWords {
                    cycle: cycle as u64,
                    rs1_hi: high(r),
                    rs2_hi: high(s),
                    rd_hi_pre: high(old),
                    rd_hi_post: high(new),
                }
            );
            if (i + 1).is_multiple_of(RUN) || i + 1 == calls.len() {
                let read = &trace.facts[cycle + 1];
                assert_eq!((read.rs1_value, read.rd_post_value), (high(new), high(new)));
            }
            pairs[usize::from(rd)] = new;
        }
    }
}
