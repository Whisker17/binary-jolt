use binary_jolt_arith::{
    straddle::{Family, Pair},
    AccessKind, Addon, Configuration, Layout, PortBytecode, PortFixture, TraceExponent,
};
use binary_jolt_isa::{decode_elf, DecodeMode, ImageWords, PortCycle};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_prover::{
    continuation::{assemble_port_fixture, AdmittedCut, ChunkingError, StraddlePort},
    plane::BinaryJoltWitness,
};
use binary_jolt_trace::{Execution, StraddleCycle};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::statement::Statement;
use common::{
    jolt_device::{MemoryConfig, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_program::execution::{JoltProgram, TraceInputs};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::asm;

pub(crate) const RD_PRE: u64 = 0x5a5a_0f0f_3c3c_9696;
pub(crate) const DATA: u64 = 0x0123_4567_89ab_cdef;
pub(crate) const M: [u64; 2] = [0x8877_6655_4433_2211, 0xffee_ddcc_bbaa_9988];
/// The heap word that `prologue` addresses through x9, from the entry PC.
pub(crate) const HEAP: u64 = 0x1000;

/// Loads `value` into `rd` through x7.
pub(crate) fn li(rd: u8, value: u64) -> [u32; 8] {
    let li32 = |rd, value: u64| {
        let low = (value as i32) << 20 >> 20;
        [
            asm::lui(rd, (value as i32).wrapping_sub(low) >> 12),
            asm::addiw(rd, rd, low),
        ]
    };
    let [high, high_low] = li32(rd, value >> 32);
    let [low, low_low] = li32(7, value);
    [
        high,
        high_low,
        asm::slli(rd, rd, 32),
        low,
        low_low,
        asm::slli(7, 7, 32),
        asm::srli(7, 7, 32),
        asm::or(rd, rd, 7),
    ]
}

/// One access of `kind` at `displacement` bytes above x2. Loads write x1, or
/// x0 for the zero-destination kinds; stores take their data from x3.
fn access(kind: AccessKind, displacement: i32) -> u32 {
    match kind {
        AccessKind::LH => asm::lh(1, 2, displacement),
        AccessKind::LHU => asm::lhu(1, 2, displacement),
        AccessKind::LW => asm::lw(1, 2, displacement),
        AccessKind::LWU => asm::lwu(1, 2, displacement),
        AccessKind::LD => asm::ld(1, 2, displacement),
        AccessKind::LOAD2_X0 => asm::lh(0, 2, displacement),
        AccessKind::LOAD4_X0 => asm::lw(0, 2, displacement),
        AccessKind::LOAD8_X0 => asm::ld(0, 2, displacement),
        AccessKind::SH => asm::sh(2, 3, displacement),
        AccessKind::SW => asm::sw(2, 3, displacement),
        AccessKind::SD => asm::sd(2, 3, displacement),
        _ => panic!("{kind:?} never straddles"),
    }
}

pub(crate) fn pairs() -> impl Iterator<Item = Pair> {
    Family::ALL
        .into_iter()
        .flat_map(|family| family.pairs().iter().copied())
}

/// x9 = the heap word, x3 = DATA, x5 and x6 = M, x8 = RD_PRE.
pub(crate) fn prologue() -> Vec<u32> {
    let mut words = vec![asm::auipc(9, 1)];
    for (register, value) in [(3, DATA), (5, M[0]), (6, M[1]), (8, RD_PRE)] {
        words.extend(li(register, value));
    }
    words
}

/// Stores M at the heap word and sets x1 = RD_PRE and x2 so that
/// displacement 7 reaches byte `offset` of the heap word.
pub(crate) fn setup(offset: u8) -> [u32; 4] {
    [
        asm::sd(9, 5, 0),
        asm::sd(9, 6, 8),
        asm::addi(1, 8, 0),
        asm::addi(2, 9, i32::from(offset) - 7),
    ]
}

/// `prologue`, then `setup(offset)` and the access of each pair.
pub(crate) fn sweep(pairs: impl IntoIterator<Item = Pair>) -> Vec<u32> {
    let mut words = prologue();
    for pair in pairs {
        words.extend(setup(pair.offset));
        words.push(access(pair.kind, 7));
    }
    words
}

pub(crate) struct Program {
    pub(crate) words: Vec<u32>,
    pub(crate) bytecode: PortBytecode,
    pub(crate) image: Vec<(u64, u64)>,
    pub(crate) entry: u64,
    pub(crate) lowest: u64,
    source: JoltProgram,
    fixture: PortFixture,
    config: MemoryConfig,
    protected: ProtectedWords,
}

pub(crate) struct Run {
    pub(crate) log_T: TraceExponent,
    pub(crate) execution: Execution,
    pub(crate) ports: Vec<PortCycle>,
    pub(crate) straddles: Vec<StraddleCycle>,
    pub(crate) statement: Statement,
}

pub(crate) type Chunk = (AdmittedCut, BinaryJoltWitness, Option<Snapshot>);

impl Program {
    /// `words` then `jolt.success`, on RV64I+Zicclsm+Xbigint.
    pub(crate) fn new(words: &[u32]) -> Self {
        let mut words = words.to_vec();
        words.push(asm::jolt_success());
        let configuration = Configuration::RV64I
            .with(Addon::Zicclsm)
            .with(Addon::Xbigint);
        let fixture = PortFixture::new(configuration).unwrap();
        let profile = fixture.configuration().source_profile();
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program = decode_elf(&elf, &profile).unwrap();
        let config = MemoryConfig {
            max_untrusted_advice_size: 0,
            heap_size: 0x8000,
            program_size: Some(0x1118),
            ..MemoryConfig::default()
        };
        let memory = MemoryLayout::try_new(&config).unwrap();
        let lowest = memory.get_lowest_address();
        let log_K = (words.len() + 2).next_power_of_two().ilog2() as usize;
        let layout = Layout::new_with_configuration(log_K, 6, lowest, configuration).unwrap();
        let image = ImageWords::image_words(&program, lowest).unwrap();
        let bytecode = PortBytecode::preprocess(&program.instructions, &layout, fixture)
            .unwrap()
            .with_continuations()
            .unwrap();
        let entry = program.entry_address;
        let domain = memory.max_ram_k().unwrap() as u64;
        let protected = ProtectedWords::new(&memory, entry, bytecode.extent(), domain).unwrap();
        Self {
            words,
            bytecode,
            image,
            entry,
            lowest,
            source: JoltProgram::from_elf_bytes_with_profile(elf, profile.program_isa()),
            fixture,
            config,
            protected,
        }
    }

    fn backend(&self) -> SourceTracerBackend {
        SourceTracerBackend::for_bytecode(self.bytecode.bytecode(), DecodeMode::Strict)
            .with_protected_words(self.protected.clone())
            .with_misaligned_accesses(true)
    }

    fn inputs(&self) -> TraceInputs {
        TraceInputs::new(vec![], vec![], vec![], self.config)
    }

    pub(crate) fn run(&self, log_T: TraceExponent) -> Run {
        let backend = self.backend();
        let inputs = self.inputs();
        crate::segment_replay::assert_replays(
            &backend,
            &self.source,
            inputs.clone(),
            self.bytecode.bytecode(),
            DecodeMode::Strict,
            Some(self.protected.clone()),
        );
        let output = Execution::trace_ports_with_straddles(
            &backend,
            &self.source,
            inputs,
            self.fixture.decoder(),
            self.bytecode.bytecode(),
            &self.image,
            self.entry,
        )
        .unwrap();
        let (execution, ports, straddles) = output.trace;
        let statement = Statement {
            device: output.device,
            continuation: None,
        };
        Run {
            log_T,
            execution,
            ports,
            straddles,
            statement,
        }
    }

    pub(crate) fn assemble(
        &self,
        run: &Run,
        straddles: &[StraddlePort],
        chunk_rows: &[usize],
        ram_exponents: Option<&[u8]>,
    ) -> Result<Vec<Chunk>, ChunkingError> {
        let facts = &run.execution.facts[..run.execution.source_rows];
        assemble_port_fixture(
            &self.bytecode,
            &run.statement,
            run.log_T,
            self.entry,
            &self.image,
            facts,
            &run.ports,
            straddles,
            chunk_rows,
            ram_exponents,
        )
    }
}

impl Run {
    pub(crate) fn ports(&self) -> Vec<StraddlePort> {
        self.straddles
            .iter()
            .map(|straddle| StraddlePort {
                cycle: straddle.cycle,
                family: if straddle.pair.kind.is_store() {
                    Family::StraddleStore
                } else {
                    Family::StraddleLoad
                },
                words: straddle.words.clone(),
            })
            .collect()
    }
}
