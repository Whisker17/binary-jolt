//! Executed workloads for the adapter and whole-pipeline measurements.
//! Legacy kernel diagnostics also accept `RV64I_WORKLOAD=looped`; an unset
//! variable or `wide` retains their legacy geometry. Whole runs use `--workload`.

use self::interp::Machine;
use binary_jolt_arith::{Bytecode, Configuration, CycleFacts, Layout, TraceExponent, Variant};
use binary_jolt_isa::{decode_instruction, SourceTraceRow, INSTRUCTION_BYTES};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::{
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    plane::{BinaryJoltWitness, TraceRef, WitnessTraceRef},
};
use binary_jolt_trace::{adapt, Execution};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::{
    statement::{CheckedInputs, Statement, LOG_T_MAX},
    whir::verify::WhirBits,
};
use common::{
    constants::{RAM_START_ADDRESS, RISCV_REGISTER_COUNT},
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use jolt_riscv::{RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
    sync::Arc,
};
use thiserror::Error as DeriveError;

#[expect(
    dead_code,
    reason = "the common assembler serves the entire RV64I corpus"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
pub(crate) mod asm;
#[expect(
    dead_code,
    reason = "the shared harness also exposes facts for integration tests"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/harness.rs"]
mod harness;
#[expect(
    dead_code,
    reason = "the common interpreter also exposes fixture inspectors"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/interp.rs"]
mod interp;
#[expect(
    dead_code,
    reason = "only the replay's initial state is needed by this bench"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/replay.rs"]
mod replay;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Workload {
    #[default]
    Looped,
    Wide,
}

impl Workload {
    pub fn name(self) -> &'static str {
        match self {
            Self::Looped => "looped",
            Self::Wide => "wide",
        }
    }
}

const LOG_K: usize = 20;
const DATA_BYTES: usize = 1 << 15;
const SEED: [u8; 32] = [0x5b; 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq, DeriveError)]
pub enum FixtureError {
    #[error("fixture trace exponent {log_t} is outside 2..={}", LOG_T_MAX)]
    TraceLogOutOfRange { log_t: u8 },
    #[error(
        "wide fixture bytecode exponent {log_k} is outside 6..={}",
        Configuration::RV64I.max_log_bytecode()
    )]
    BytecodeLogOutOfRange { log_k: u8 },
}

struct Geometry {
    program_rows: usize,
    memory_layout: MemoryLayout,
    ram_words: usize,
    layout: Layout,
}

impl Geometry {
    fn heap_start(&self) -> u64 {
        self.memory_layout.heap_end - self.memory_layout.heap_size
    }
}

#[derive(Default)]
pub struct DynamicMix {
    pub cycles: usize,
    pub shift: usize,
    pub alu: usize,
    pub branches: usize,
    pub ram_access: usize,
    pub loads: usize,
    pub stores: usize,
    pub key: usize,
    pub taken_branch: usize,
    pub jalr: usize,
    pub register_write: usize,
    pub visited_rows: usize,
    pub declared_data_bytes: usize,
    pub unique_data_words: usize,
    pub data_span_bytes: usize,
}

impl Display for DynamicMix {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "dynamic_cycles={} dynamic_shift={} dynamic_alu={} dynamic_branches={} dynamic_ram_access={} dynamic_loads={} dynamic_stores={} dynamic_key={} dynamic_taken_branch={} dynamic_jalr={} dynamic_register_write={} visited_rows={} declared_data_bytes={} unique_data_words={} data_span_bytes={}",
            self.cycles,
            self.shift,
            self.alu,
            self.branches,
            self.ram_access,
            self.loads,
            self.stores,
            self.key,
            self.taken_branch,
            self.jalr,
            self.register_write,
            self.visited_rows,
            self.declared_data_bytes,
            self.unique_data_words,
            self.data_span_bytes,
        )
    }
}

/// The witness's typed trace. The timing wrappers and registries here hold the
/// default 64-bit proof state; every generated workload's layout fits it.
pub fn narrow(witness: &BinaryJoltWitness) -> Result<TraceRef<'_, u64>, Box<dyn Error>> {
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => Ok(trace),
        WitnessTraceRef::Wide(_) => Err("benchmark proof state uses 64-bit replay records".into()),
    }
}

pub struct WitnessFixture<S: BitsCommitmentProver = TransparentBits> {
    pub witness: BinaryJoltWitness,
    pub statement: Statement,
    pub preprocessing: ProverPreprocessing<S>,
    pub mix: DynamicMix,
}

impl WitnessFixture<TransparentBits> {
    pub fn new(log_t: u8) -> Result<Self, Box<dyn Error>> {
        let fixture = TraceFixture::new(log_t)?;
        Self::from_trace(fixture)
    }
}

impl WitnessFixture<WhirBits> {
    /// The qualification workload must retain fixed bytecode/RAM geometry and one
    /// sheet at both trace scales; fail before timing if its layout changes.
    pub fn fixed20(log_t: u8) -> Result<Self, Box<dyn Error>> {
        let fixture = Self::from_trace(TraceFixture::terminating_diagnostic(log_t, 20)?)?;
        let layout = fixture.witness.layout();
        let geometry = (
            layout.log_K_bytecode(),
            layout.log_K_ram(),
            layout.log_sheets(),
        );
        if geometry != (20, 20, 0) || fixture.witness.cycle_count() != 1_usize << log_t {
            return Err(format!("fixed20 geometry or cycle count changed: {geometry:?}").into());
        }
        Ok(fixture)
    }

    pub fn terminating(log_t: u8) -> Result<Self, Box<dyn Error>> {
        Self::from_trace(TraceFixture::terminating(log_t)?)
    }
}

impl<S: BitsCommitmentProver<VerifierSetup = ()>> WitnessFixture<S>
where
    S::ProverSetup: Default,
{
    pub fn from_trace(fixture: TraceFixture<S>) -> Result<Self, Box<dyn Error>> {
        let execution = fixture.adapt()?;
        let checked = fixture.checked(&execution)?;
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            fixture.preprocessing.shared_bytecode().clone(),
            &execution.facts,
            fixture.preprocessing.initial_ram(&checked),
        )?;
        Ok(Self {
            witness,
            statement: fixture.statement,
            preprocessing: fixture.preprocessing,
            mix: fixture.mix,
        })
    }

    pub fn checked(&self) -> Result<CheckedInputs<'_, S>, Box<dyn Error>> {
        Ok(CheckedInputs::of_statement(
            &self.preprocessing,
            &self.statement,
            self.witness.trace_exponent()?,
            self.witness.layout().log_K_ram() as u8,
            self.witness.final_pc(),
        )?)
    }
}

/// Executed architectural transitions retained for untimed pipeline setup.
/// Initial memory includes the program image; terminating workloads execute their I/O stores.
pub struct TraceFixture<S: BitsCommitmentProver = TransparentBits> {
    pub log_t: TraceExponent,
    pub log_k_ram: u8,
    pub rows: Vec<SourceTraceRow>,
    pub statement: Statement,
    pub preprocessing: ProverPreprocessing<S>,
    pub mix: DynamicMix,
}

impl TraceFixture<TransparentBits> {
    pub fn new(log_t: u8) -> Result<Self, Box<dyn Error>> {
        match std::env::var("RV64I_WORKLOAD").as_deref() {
            Ok("looped") => return Self::looped(log_t),
            Ok("wide") | Err(std::env::VarError::NotPresent) => {}
            Ok(_) | Err(std::env::VarError::NotUnicode(_)) => {
                return Err("RV64I_WORKLOAD must be wide or looped".into());
            }
        }
        let geometry = Self::geometry(LOG_K, DATA_BYTES)?;
        let words = Self::generated_program(&geometry, false);
        TraceTemplate::new(log_t, geometry, words, false)?.execute()
    }
}

impl<S: BitsCommitmentProver<VerifierSetup = ()>> TraceFixture<S>
where
    S::ProverSetup: Default,
{
    pub fn workload(log_t: u8, workload: Workload) -> Result<Self, Box<dyn Error>> {
        match workload {
            Workload::Looped => Self::looped(log_t),
            Workload::Wide => Self::terminating(log_t),
        }
    }

    /// Counted hash-like blocks traverse a masked data ring and execute their final I/O stores.
    pub fn looped(log_t: u8) -> Result<Self, Box<dyn Error>> {
        Self::check_log_t(log_t)?;
        if log_t < 6 {
            return Self::tiny(log_t);
        }
        let cycles = 1_usize << log_t;
        let data_bytes = (cycles / 8).clamp(256, 1 << 19).next_power_of_two();
        let mask = i32::try_from(data_bytes - 1)?;
        let mask_high = (mask + 2048) >> 12;
        let mut words = vec![
            asm::auipc(31, 0),
            asm::auipc(16, 0),
            asm::addi(16, 16, 0),
            asm::lui(17, mask_high),
            asm::addi(17, 17, mask - (mask_high << 12)),
            asm::addi(18, 16, 0),
            asm::addi(15, 0, 0),
            asm::addi(1, 0, 0x135),
        ];
        let source = Self::looped_body(2000);
        // Two counter instructions and the final branch's two skipped control rows
        // make the six-row epilogue contribute four cycles to this accounting.
        let body_and_control = cycles - words.len() - 2 - 4;
        let period = body_and_control.min(1604);
        let repeats = body_and_control / period;
        let prefix = body_and_control % period;
        let mut source_index = 0;
        Self::append_body(&mut words, &source, &mut source_index, prefix)?;
        let repeats = i32::try_from(repeats)?;
        let high = (repeats + 2048) >> 12;
        words.push(asm::lui(14, high));
        words.push(asm::addi(14, 14, repeats - (high << 12)));
        let body_start = words.len();
        source_index = 0;
        Self::append_body(&mut words, &source, &mut source_index, period - 4)?;
        words.push(asm::addi(14, 14, -1));
        words.push(asm::beq(14, 0, 3 * INSTRUCTION_BYTES as i32));
        let delta =
            INSTRUCTION_BYTES as i32 * (i32::try_from(body_start)? - i32::try_from(words.len())?);
        let high = (delta + 2048) >> 12;
        words.push(asm::auipc(13, high));
        words.push(asm::jalr(0, 13, delta - (high << 12)));
        words.push(asm::ld(1, 16, 0));
        words.push(asm::addi(14, 31, -32));
        words.push(asm::sd(14, 1, 8));
        words.push(asm::addi(1, 0, 1));
        words.push(asm::sd(14, 1, 24));
        words.push(asm::jolt_success());
        let program_rows = words.len().next_power_of_two();
        let geometry = Self::geometry(program_rows.trailing_zeros() as usize, data_bytes)?;
        let delta = i32::try_from(geometry.heap_start() - RAM_START_ADDRESS - INSTRUCTION_BYTES)?;
        let high = (delta + 2048) >> 12;
        words[1] = asm::auipc(16, high);
        words[2] = asm::addi(16, 16, delta - (high << 12));
        words.resize(program_rows, asm::addi(0, 0, 0));
        TraceTemplate::new(log_t, geometry, words, true)?.execute()
    }

    fn looped_body(cycles: usize) -> Vec<u32> {
        (0..cycles)
            .map(|index| {
                let slot = index % 100;
                let rd = 1 + (index % 12) as u8;
                let rs1 = 1 + ((index + 7) % 12) as u8;
                let rs2 = 1 + ((index + 3) % 12) as u8;
                match slot {
                    0..=19 => {
                        let offset = 8 * slot as i32;
                        match slot % 4 {
                            0 => asm::ld(rd, 18, offset),
                            1 => asm::lw(rd, 18, offset),
                            2 => asm::lwu(rd, 18, offset),
                            _ => asm::lbu(rd, 18, offset),
                        }
                    }
                    20..=27 => {
                        let offset = 8 * (slot - 20) as i32;
                        if slot % 2 == 0 {
                            asm::sd(18, rs2, offset)
                        } else {
                            asm::sw(18, rs2, offset)
                        }
                    }
                    28..=37 => {
                        if slot % 2 == 0 {
                            asm::beq(rs1, rs1, 2 * INSTRUCTION_BYTES as i32)
                        } else {
                            asm::bne(rs1, rs1, 2 * INSTRUCTION_BYTES as i32)
                        }
                    }
                    38..=57 => match slot % 4 {
                        0 => asm::slli(rd, rs1, 13),
                        1 => asm::srli(rd, rs1, 17),
                        2 => asm::sll(rd, rs1, rs2),
                        _ => asm::srl(rd, rs1, rs2),
                    },
                    97 => asm::addi(15, 15, 256),
                    98 => asm::and(15, 15, 17),
                    99 => asm::add(18, 16, 15),
                    _ => match slot % 6 {
                        0 => asm::xor(rd, rs1, rs2),
                        1 => asm::add(rd, rs1, rs2),
                        2 => asm::and(rd, rs1, rs2),
                        3 => asm::or(rd, rs1, rs2),
                        4 => asm::addi(rd, rs1, 37),
                        _ => asm::xori(rd, rs1, 0x5b),
                    },
                }
            })
            .collect()
    }

    pub fn terminating(log_t: u8) -> Result<Self, Box<dyn Error>> {
        Self::terminating_diagnostic(
            log_t,
            log_t
                .saturating_sub(2)
                .clamp(6, Configuration::RV64I.max_log_bytecode() as u8),
        )
    }

    /// Explicit alternate geometry for diagnostics; the target workload uses `terminating`.
    pub fn terminating_diagnostic(log_t: u8, log_k: u8) -> Result<Self, Box<dyn Error>> {
        Self::terminating_template(log_t, log_k)?.execute()
    }

    /// Reusable program/input only: no emulated row or witness is retained.
    pub fn terminating_template(log_t: u8, log_k: u8) -> Result<TraceTemplate<S>, Box<dyn Error>> {
        Self::check_log_t(log_t)?;
        if !(6..=Configuration::RV64I.max_log_bytecode()).contains(&usize::from(log_k)) {
            return Err(FixtureError::BytecodeLogOutOfRange { log_k }.into());
        }
        if log_t < 6 {
            return Self::tiny_template(log_t);
        }
        let program_rows = 1_usize << log_k;
        let data_words = 4096.min(program_rows / 2);
        let geometry = Self::geometry(usize::from(log_k), data_words * 8)?;
        let mut words = Self::generated_program(&geometry, true);
        let setup = 35;
        // The final loop branch skips two control instructions before the six-row epilogue.
        let epilogue = 4;
        let cycles = 1_usize << log_t;
        let source = words[33..words.len() - 1].to_vec();
        let static_budget = program_rows - setup - 4 - 6;
        let mut static_rows = 0;
        let max_body = source
            .iter()
            .take_while(|word| {
                static_rows += 1 + usize::from(**word & 0x707f == 0x63);
                static_rows <= static_budget
            })
            .count();
        let body_and_control = cycles - setup - epilogue;
        let max_period = max_body + 4;
        let mut repeats = body_and_control.div_ceil(max_period);
        let mut period = body_and_control / repeats;
        let mut prefix = body_and_control % repeats;
        loop {
            let body_cycles = prefix + period - 4;
            let used_rows = source
                .iter()
                .take(body_cycles)
                .map(|word| 1 + usize::from(*word & 0x707f == 0x63))
                .sum::<usize>();
            if body_cycles <= source.len() && used_rows <= static_budget {
                break;
            }
            period = period
                .checked_sub(1)
                .filter(|period| *period >= 4)
                .ok_or("terminating workload cannot fit its counted body")?;
            repeats = body_and_control / period;
            prefix = body_and_control % period;
        }
        let mut source_index = 0;
        let mut executed = words[..33].to_vec();
        Self::append_body(&mut executed, &source, &mut source_index, prefix)?;
        let repeats = i32::try_from(repeats)?;
        let high = (repeats + 2048) >> 12;
        executed.push(asm::lui(14, high));
        executed.push(asm::addi(14, 14, repeats - (high << 12)));
        let body_start = executed.len();
        Self::append_body(&mut executed, &source, &mut source_index, period - 4)?;
        executed.push(asm::addi(14, 14, -1));
        executed.push(asm::beq(14, 0, 3 * INSTRUCTION_BYTES as i32));
        let delta = INSTRUCTION_BYTES as i32
            * (i32::try_from(body_start)? - i32::try_from(executed.len())?);
        let high = (delta + 2048) >> 12;
        executed.push(asm::auipc(13, high));
        executed.push(asm::jalr(0, 13, delta - (high << 12)));
        executed.push(asm::ld(1, 15, -1024));
        executed.push(asm::addi(14, 31, -32));
        executed.push(asm::sd(14, 1, 8));
        executed.push(asm::addi(1, 0, 1));
        executed.push(asm::sd(14, 1, 24));
        executed.push(asm::jolt_success());
        if executed.len() > program_rows {
            return Err("terminating workload exceeds its declared bytecode geometry".into());
        }
        words[..executed.len()].copy_from_slice(&executed);
        TraceTemplate::new(log_t, geometry, words, true)
    }

    fn check_log_t(log_t: u8) -> Result<(), FixtureError> {
        if !(2..=LOG_T_MAX).contains(&log_t) {
            return Err(FixtureError::TraceLogOutOfRange { log_t });
        }
        Ok(())
    }

    fn tiny(log_t: u8) -> Result<Self, Box<dyn Error>> {
        Self::tiny_template(log_t)?.execute()
    }

    fn tiny_template(log_t: u8) -> Result<TraceTemplate<S>, Box<dyn Error>> {
        TraceTemplate::new(
            log_t,
            Self::geometry(2, 0)?,
            vec![asm::auipc(31, 0), asm::jolt_success()],
            true,
        )
    }

    fn append_body(
        words: &mut Vec<u32>,
        source: &[u32],
        source_index: &mut usize,
        cycles: usize,
    ) -> Result<(), Box<dyn Error>> {
        for _ in 0..cycles {
            let word = *source
                .get(*source_index)
                .ok_or("terminating body exhausted its source")?;
            *source_index += 1;
            if word & 0x707f == 0x63 {
                // The generator's BEQ compares one register with itself and skips a row.
                let register = ((word >> 15) & 31) as u8;
                words.push(asm::beq(register, register, 2 * INSTRUCTION_BYTES as i32));
                words.push(asm::addi(0, 0, 0));
            } else {
                words.push(word);
            }
        }
        Ok(())
    }
}

impl<S: BitsCommitmentProver<VerifierSetup = ()>> TraceFixture<S>
where
    S::ProverSetup: Default,
{
    fn geometry(log_k: usize, data_bytes: usize) -> Result<Geometry, Box<dyn Error>> {
        let program_rows = 1_usize << log_k;
        let program_bytes = INSTRUCTION_BYTES * program_rows as u64;
        let memory_layout = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: data_bytes as u64,
            program_size: Some(program_bytes),
        })?;
        // The RAM member shares the five-bit architectural register geometry.
        let ram_words = memory_layout
            .max_ram_k()?
            .max(usize::from(RISCV_REGISTER_COUNT));
        let log_k_ram = ram_words.trailing_zeros() as usize;
        let layout = Layout::new(log_k, log_k_ram, memory_layout.get_lowest_address())?;
        Ok(Geometry {
            program_rows,
            memory_layout,
            ram_words,
            layout,
        })
    }
}

pub struct TraceTemplate<S: BitsCommitmentProver> {
    pub log_t: TraceExponent,
    program: Vec<(u64, u32)>,
    pub preprocessing: ProverPreprocessing<S>,
    pub statement: Statement,
    geometry: Geometry,
    terminating: bool,
}
pub struct TraceSample {
    pub rows: Vec<SourceTraceRow>,
    pub statement: Statement,
    pub mix: DynamicMix,
}
impl<S: BitsCommitmentProver<VerifierSetup = ()>> TraceTemplate<S>
where
    S::ProverSetup: Default,
{
    fn new(
        log_t: u8,
        geometry: Geometry,
        words: Vec<u32>,
        terminating: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let layout = &geometry.layout;
        let program: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(index, word)| (RAM_START_ADDRESS + INSTRUCTION_BYTES * index as u64, *word))
            .collect();
        let bytecode = Arc::new(harness::bytecode(&program, layout));
        let image_start = (RAM_START_ADDRESS - layout.lowest_address()) / 8;
        let image = words
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(index, pair)| {
                (
                    image_start + index as u64,
                    u64::from(pair[0]) | (u64::from(pair[1]) << 32),
                )
            })
            .collect();
        let preprocessing = ProverPreprocessing::new(
            Arc::clone(&bytecode),
            image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            S::ProverSetup::default(),
            RAM_START_ADDRESS,
        )?;
        let statement = Statement {
            continuation: None,
            device: JoltDevice {
                memory_layout: geometry.memory_layout.clone(),
                ..JoltDevice::default()
            },
        };
        Ok(Self {
            program,
            preprocessing,
            statement,
            log_t: TraceExponent::try_from(u64::from(log_t))?,
            geometry,
            terminating,
        })
    }

    pub fn trace(&self, on_start: impl FnOnce()) -> Result<TraceSample, Box<dyn Error>> {
        let preprocessing = &self.preprocessing;
        let mut statement = self.statement.clone();
        let Geometry {
            program_rows,
            ram_words,
            ref layout,
            ..
        } = self.geometry;
        let log_k_ram = layout.log_K_ram();
        let log_t = self.log_t.get();
        let data_bytes = self.geometry.memory_layout.heap_size as usize;
        let terminating = self.terminating;
        let bytecode = preprocessing.bytecode();
        let checked = CheckedInputs::of_statement(
            preprocessing,
            &statement,
            self.log_t,
            log_k_ram as u8,
            RAM_START_ADDRESS,
        )?;
        let initial_ram = preprocessing.initial_ram(&checked);
        let mut machine = Machine::new(
            &self.program,
            RAM_START_ADDRESS,
            layout.lowest_address(),
            log_k_ram as u8,
            ram_words,
        )?;
        for &(index, value) in &initial_ram {
            machine.set_ram_word(index, value)?;
        }
        drop(initial_ram);
        let cycles = 1_usize << log_t;
        let mut rows = Vec::with_capacity(cycles);
        let mut visited = vec![false; program_rows];
        let mut data_visited = vec![false; data_bytes / 8];
        let data_start = self.geometry.heap_start();
        let mut data_min = data_bytes;
        let mut data_max = 0;
        let mut mix = DynamicMix {
            cycles,
            declared_data_bytes: data_bytes,
            ..DynamicMix::default()
        };
        let profile = bytecode.configuration().source_profile();
        on_start();
        for _ in 0..cycles {
            let index = bytecode
                .index_of_pc(machine.pc())
                .ok_or("interpreter fetched a PC missing from bytecode")?;
            let row = &bytecode.rows()[index];
            let variant = row
                .variant
                .ok_or("interpreter fetched an invalid bytecode row")?;
            if matches!(variant, Variant::SUCCESS | Variant::EBREAK) {
                break;
            }
            let record = machine.step()?;
            let shift = variant.shift().is_some();
            let branch = variant.branch().is_some();
            let jump = matches!(
                variant,
                Variant::JAL | Variant::JAL_X0 | Variant::JALR | Variant::JALR_X0
            );
            mix.shift += usize::from(shift);
            mix.branches += usize::from(branch);
            mix.alu += usize::from(record.access.is_none() && !shift && !branch && !jump);
            if let Some(access) = record.access {
                let address = layout.lowest_address() + 8 * access.word_index;
                if (data_start..data_start + data_bytes as u64).contains(&address) {
                    let offset = usize::try_from(address - data_start)?;
                    if !data_visited[offset / 8] {
                        data_visited[offset / 8] = true;
                        mix.unique_data_words += 1;
                    }
                    data_min = data_min.min(offset);
                    data_max = data_max.max(offset + 8);
                }
            }
            mix.ram_access += usize::from(record.access.is_some());
            mix.loads += usize::from(record.access.is_some_and(|access| !access.is_store));
            mix.stores += usize::from(record.access.is_some_and(|access| access.is_store));
            mix.key += usize::from(variant.key_kind().is_some());
            mix.taken_branch += usize::from(
                variant.branch().is_some() && record.next_pc != record.pc + INSTRUCTION_BYTES,
            );
            mix.jalr += usize::from(matches!(variant, Variant::JALR | Variant::JALR_X0));
            mix.register_write += usize::from(row.rd != 0 && !variant.is_store());
            if !visited[index] {
                mix.visited_rows += 1;
                visited[index] = true;
            }
            let instruction = decode_instruction(record.word, record.pc, false, &profile)?;
            let operands = instruction.row().operands;
            let registers = RegisterState {
                rs1: operands.rs1.map(|register| RegisterRead {
                    register,
                    value: record.rs1_value,
                }),
                rs2: operands.rs2.map(|register| RegisterRead {
                    register,
                    value: record.rs2_value,
                }),
                rd: operands.rd.map(|register| RegisterWrite {
                    register,
                    pre_value: record.rd_pre_value,
                    post_value: record.rd_post_value,
                }),
            };
            let ram = record.access.map_or(RamAccess::NoOp, |access| {
                let address = layout.lowest_address() + 8 * access.word_index;
                if access.is_store {
                    RamAccess::Write(RamWrite {
                        address,
                        pre_value: access.word_before,
                        post_value: access.word_after,
                    })
                } else {
                    RamAccess::Read(RamRead {
                        address,
                        value: access.word_before,
                    })
                }
            });
            rows.push(SourceTraceRow::new(
                u32::try_from(index)?,
                record.pc,
                record.next_pc,
                registers,
                ram,
            ));
        }
        if terminating {
            let io = &statement.device.memory_layout;
            let index = |address| (address - layout.lowest_address()) / 8;
            statement.device.outputs = machine
                .ram_word(index(io.output_start))?
                .to_le_bytes()
                .to_vec();
        }
        mix.data_span_bytes = data_max.saturating_sub(data_min);
        drop(machine);
        drop(visited);
        Ok(TraceSample {
            rows,
            statement,
            mix,
        })
    }

    pub fn witness(
        &self,
        on_start: impl FnOnce(),
        on_sealed: impl FnOnce(),
    ) -> Result<(BinaryJoltWitness, Statement), Box<dyn Error>> {
        let sample = self.trace(on_start)?;
        let execution = adapt_workload(
            &self.preprocessing,
            &sample.statement,
            self.log_t,
            &sample.rows,
        )?;
        let checked = CheckedInputs::of_statement(
            &self.preprocessing,
            &sample.statement,
            self.log_t,
            execution.log_K_ram,
            execution.final_pc(),
        )?;
        on_sealed();
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            self.preprocessing.shared_bytecode().clone(),
            &execution.facts,
            self.preprocessing.initial_ram(&checked),
        )?;
        Ok((witness, sample.statement))
    }

    /// This workload's witness under `configuration`, built from its `rv64i`
    /// facts: the adapter traces only `rv64i`, and an M-free program lowers to
    /// the same rows under every configuration without expansion rows.
    pub fn witness_under(
        self,
        configuration: Configuration,
    ) -> Result<WitnessFixture<S>, Box<dyn Error>> {
        let sample = self.trace(|| {})?;
        let execution = adapt_workload(
            &self.preprocessing,
            &sample.statement,
            self.log_t,
            &sample.rows,
        )?;
        let native = &self.geometry.layout;
        let layout = Layout::new_with_configuration(
            native.log_K_bytecode(),
            native.log_K_ram(),
            native.lowest_address(),
            configuration,
        )?;
        let bytecode = Arc::new(harness::bytecode(&self.program, &layout));
        let pcs =
            |bytecode: &Bytecode| bytecode.rows().iter().map(|row| row.pc).collect::<Vec<_>>();
        if pcs(&bytecode) != pcs(self.preprocessing.bytecode()) {
            return Err(format!("{configuration} lowers the workload to other rows").into());
        }
        let preprocessing = ProverPreprocessing::new(
            Arc::clone(&bytecode),
            self.preprocessing.image(),
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            S::ProverSetup::default(),
            self.preprocessing.program().metadata().entry_pc,
        )?;
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &sample.statement,
            self.log_t,
            execution.log_K_ram,
            execution.final_pc(),
        )?;
        let witness = BinaryJoltWitness::from_facts(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &execution.facts,
            preprocessing.initial_ram(&checked),
        )?;
        Ok(WitnessFixture {
            witness,
            statement: sample.statement,
            preprocessing,
            mix: sample.mix,
        })
    }

    fn execute(self) -> Result<TraceFixture<S>, Box<dyn Error>> {
        let sample = self.trace(|| {})?;
        Ok(TraceFixture {
            log_t: self.log_t,
            log_k_ram: self.geometry.layout.log_K_ram() as u8,
            rows: sample.rows,
            statement: sample.statement,
            preprocessing: self.preprocessing,
            mix: sample.mix,
        })
    }
}

impl<S: BitsCommitmentProver<VerifierSetup = ()>> TraceFixture<S>
where
    S::ProverSetup: Default,
{
    pub fn adapt(&self) -> Result<Execution, Box<dyn Error>> {
        adapt_workload(&self.preprocessing, &self.statement, self.log_t, &self.rows)
    }

    pub fn checked(&self, execution: &Execution) -> Result<CheckedInputs<'_, S>, Box<dyn Error>> {
        Ok(CheckedInputs::of_statement(
            &self.preprocessing,
            &self.statement,
            self.log_t,
            execution.log_K_ram,
            execution.final_pc(),
        )?)
    }

    fn generated_program(geometry: &Geometry, terminating: bool) -> Vec<u32> {
        let program_rows = geometry.program_rows;
        let data_words = geometry.memory_layout.heap_size as usize / 8;
        let data_offset = (geometry.heap_start() - RAM_START_ADDRESS) as i32;
        let mut rng = StdRng::from_seed(SEED);
        let mut words = Vec::with_capacity(program_rows);
        words.push(asm::auipc(31, 0));
        // Sixteen immutable address registers cover up to 4096 heap words.
        // Each centre admits its entire 256-word block with a signed 12-bit offset.
        for register in 15..31 {
            let target = data_offset + i32::from(register - 15) * 2048 + 1024;
            let delta = target - (INSTRUCTION_BYTES as usize * words.len()) as i32;
            let high = (delta + 2048) >> 12;
            words.push(asm::auipc(register, high));
            words.push(asm::addi(register, register, delta - (high << 12)));
        }
        while words.len() < program_rows - 1 {
            let register_limit = if terminating { 14 } else { 15 };
            let rd = rng.gen_range(1..register_limit);
            let rs1 = rng.gen_range(0..register_limit);
            let rs2 = rng.gen_range(0..register_limit);
            let immediate = rng.gen_range(-2048..2048);
            let choice = rng.gen_range(0..100);
            let word = match choice {
                0..=34 => {
                    let address_word: usize = if rng.gen_ratio(9, 10) {
                        rng.gen_range(0..64.min(data_words))
                    } else {
                        rng.gen_range(0..data_words)
                    };
                    let address_register = 15 + (address_word / 256) as u8;
                    let offset = (8 * (address_word % 256)) as i32 - 1024;
                    if choice < 25 {
                        match rng.gen_range(0..7) {
                            0 => asm::lb(rd, address_register, offset),
                            1 => asm::lbu(rd, address_register, offset),
                            2 => asm::lh(rd, address_register, offset),
                            3 => asm::lhu(rd, address_register, offset),
                            4 => asm::lw(rd, address_register, offset),
                            5 => asm::lwu(rd, address_register, offset),
                            _ => asm::ld(rd, address_register, offset),
                        }
                    } else {
                        match rng.gen_range(0..4) {
                            0 => asm::sb(address_register, rs2, offset),
                            1 => asm::sh(address_register, rs2, offset),
                            2 => asm::sw(address_register, rs2, offset),
                            _ => asm::sd(address_register, rs2, offset),
                        }
                    }
                }
                35..=39 => match rng.gen_range(0..6) {
                    0 => asm::sll(rd, rs1, rs2),
                    1 => asm::srl(rd, rs1, rs2),
                    2 => asm::sra(rd, rs1, rs2),
                    3 => asm::slli(rd, rs1, rng.gen_range(0..64)),
                    4 => asm::srli(rd, rs1, rng.gen_range(0..64)),
                    _ => asm::srai(rd, rs1, rng.gen_range(0..64)),
                },
                40..=47 => match rng.gen_range(0..4) {
                    0 => asm::slt(rd, rs1, rs2),
                    1 => asm::sltu(rd, rs1, rs2),
                    2 => asm::slti(rd, rs1, immediate),
                    _ => asm::sltiu(rd, rs1, immediate),
                },
                48..=59 => {
                    // Equal operands fix half the branches taken, regardless of data.
                    let skip = if words.len() == program_rows - 2 {
                        1
                    } else {
                        2
                    };
                    let offset = skip * INSTRUCTION_BYTES as i32;
                    if choice < 54 {
                        asm::beq(rs1, rs1, offset)
                    } else {
                        asm::bne(rs1, rs1, offset)
                    }
                }
                60..=62 => asm::addi(0, rs1, immediate),
                _ => match rng.gen_range(0..10) {
                    0 => asm::add(rd, rs1, rs2),
                    1 => asm::sub(rd, rs1, rs2),
                    2 => asm::xor(rd, rs1, rs2),
                    3 => asm::and(rd, rs1, rs2),
                    4 => asm::or(rd, rs1, rs2),
                    5 => asm::addi(rd, rs1, immediate),
                    6 => asm::xori(rd, rs1, immediate),
                    7 => asm::andi(rd, rs1, immediate),
                    8 => asm::ori(rd, rs1, immediate),
                    _ => asm::addiw(rd, rs1, immediate),
                },
            };
            words.push(word);
        }
        words.push(asm::jalr(0, 31, INSTRUCTION_BYTES as i32));
        words
    }
}

fn adapt_workload<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    log_t: TraceExponent,
    rows: &[SourceTraceRow],
) -> Result<Execution, Box<dyn Error>> {
    let bytecode = preprocessing.bytecode();
    let mut execution = adapt(
        bytecode,
        &preprocessing.image(),
        &statement.device.memory_layout,
        preprocessing.program().metadata().entry_pc,
        rows,
        &[],
    )?;
    let cycles = log_t.cycles();
    if execution.facts.len() < cycles {
        let stall = CycleFacts::stall(bytecode, execution.final_pc())
            .ok_or("benchmark trace ends at no halt")?;
        execution.facts.resize(cycles, stall);
    }
    Ok(execution)
}
