use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::records::KeccakRecord;
use binary_jolt_arith::straddle::StraddleCycle;
use binary_jolt_arith::{bytecode::Mode, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, KeccakCall, PortCall, PortCycle};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    continuation::capacity::CapacityPolicy,
    error::BinaryJoltProverError,
    family::FamilyCallCounts,
    plane::{BinaryJoltWitness, WitnessTraceRef},
    prover::{prove, prove_wide, CpuBackend, ProverPreprocessing},
};
use binary_jolt_trace::preprocess_with_configuration;
#[cfg(not(test))]
use binary_jolt_trace::trace_adapt;
use binary_jolt_verifier::{
    admission::Admission,
    program::{MachineConfig, ProgramMode},
    stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape},
    statement::{CheckedInputs, Statement},
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::asm;
#[cfg(test)]
use crate::segment_replay::trace_adapt;

pub const COMPILED_GUEST: &[u8] =
    include_bytes!("../../../binary-jolt-trace/tests/fixtures/keccak.elf");

pub struct Prepared<S: BitsCommitmentProver = TransparentBits> {
    pub preprocessing: ProverPreprocessing<S>,
    pub statement: Statement,
    pub witness: BinaryJoltWitness,
    pub flavours: Vec<KeccakCall>,
    pub exponents: Vec<u8>,
    pub unpadded_log_t: u8,
    pub ports: Vec<PortCycle>,
    facts: Vec<CycleFacts>,
    straddles: Vec<StraddleCycle>,
}

impl<S: BitsCommitmentProver> Prepared<S> {
    pub fn prove(&self) -> Result<Vec<u8>, BinaryJoltProverError> {
        match self.witness.trace() {
            WitnessTraceRef::Narrow(_) => prove::<S>(
                &self.preprocessing,
                &self.statement,
                &self.witness,
                &BinaryJoltBackend::optimized(),
            ),
            WitnessTraceRef::Wide(_) => prove_wide::<S>(
                &self.preprocessing,
                &self.statement,
                &self.witness,
                &BinaryJoltBackend::<_, u128>::optimized(),
                &CpuBackend,
            ),
        }
    }

    pub fn port_records(&self) -> Vec<KeccakPortRecord> {
        let layout = self.witness.layout();
        let shapes = KeccakPartition::ALL.map(|partition| {
            let calls = self
                .flavours
                .iter()
                .filter(|&&call| KeccakPartition::of(call) == partition)
                .count();
            KeccakPortShape::new(
                partition,
                calls,
                usize::from(self.witness.trace_exponent().unwrap().get()),
                layout,
            )
            .unwrap()
        });
        self.ports
            .iter()
            .filter_map(|call| {
                let PortCall::Keccak(flavour) = call.call else {
                    return None;
                };
                let record = KeccakRecord::from_cycle(call).unwrap();
                let shape = shapes[KeccakPartition::of(flavour).index()]
                    .as_ref()
                    .unwrap();
                Some(KeccakPortRecord::place(&record, shape, layout).unwrap())
            })
            .collect()
    }

    pub fn replay_ports(
        &self,
        ports: &[PortCycle],
    ) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let layout = self.witness.layout();
        let checked = CheckedInputs::of_statement(
            self.preprocessing.verifier(),
            &self.statement,
            self.witness.trace_exponent().unwrap(),
            u8::try_from(layout.log_K_ram()).unwrap(),
            self.witness.final_pc(),
        )
        .unwrap();
        BinaryJoltWitness::from_facts_with_ports(
            layout.clone(),
            self.preprocessing.shared_bytecode().clone(),
            &self.facts,
            self.preprocessing.initial_ram(&checked),
            &self.statement.device.memory_layout,
            ports,
            &self.straddles,
        )
    }
}

pub fn literal_guest(configuration: Configuration, flavour: KeccakCall) -> Vec<u8> {
    literal_guest_with_prelude(configuration, flavour, &[])
}

pub fn literal_guest_with_prelude(
    configuration: Configuration,
    flavour: KeccakCall,
    prelude: &[u32],
) -> Vec<u8> {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
    ];
    if configuration.m() || configuration.xgf128() {
        words.extend([
            asm::addi(2, 0, 3),
            asm::addi(3, 0, 1),
            asm::addi(4, 0, 5),
            asm::addi(5, 0, 2),
            asm::addi(6, 0, 7),
            asm::addi(7, 0, 4),
        ]);
    }
    if configuration.m() {
        words.push(0x0241_0433); // MUL s0,sp,tp
    }
    if configuration.xgf128() {
        words.push(0xc062_010b);
    }
    words.extend_from_slice(prelude);
    words.push(match flavour {
        KeccakCall::KeccakF => 0xc200_000b,
        KeccakCall::KeccakFXor => 0xc200_100b,
        KeccakCall::Sha3_256_64 => 0xc200_200b,
        KeccakCall::Keccak256_64 => 0xc200_300b,
    });
    words.push(asm::jolt_success());
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

pub fn prepare(
    elf: &[u8],
    configuration: Configuration,
    mode: ProgramMode,
    input: &[u8],
    log_t: Option<u8>,
) -> Prepared {
    prepare_with_scheme::<TransparentBits>(
        elf,
        configuration,
        mode,
        input,
        log_t,
        (),
        &Admission::fixture::<TransparentBits>(configuration, mode),
    )
}

pub fn prepare_with_scheme<S: BitsCommitmentProver>(
    elf: &[u8],
    configuration: Configuration,
    mode: ProgramMode,
    input: &[u8],
    requested_log_t: Option<u8>,
    scheme: S::ProverSetup,
    admission: &Admission,
) -> Prepared<S>
where
    S::VerifierSetup: Clone,
{
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65536,
        heap_size: 0x4000,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(elf, memory, DecodeMode::Strict, configuration).unwrap();
    let machine = MachineConfig {
        program: mode,
        ..MachineConfig::default()
    };
    let preprocessing = ProverPreprocessing::<S>::admitted(
        program.bytecode,
        program.image,
        machine,
        scheme,
        admission,
        program.entry_pc,
    )
    .unwrap();
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
    let memory = MemoryConfig {
        program_size: Some(
            program
                .memory_config
                .program_size
                .unwrap_or(0)
                .max(8 * (image_end - ram_start)),
        ),
        ..program.memory_config
    };
    let mut output = trace_adapt(
        elf,
        input,
        &memory,
        DecodeMode::Strict,
        preprocessing.statics().bytecode.bytecode(),
        &preprocessing.image(),
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    let unpadded_log_t = output.trace.log_T();
    let log_k_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let mut counts = FamilyCallCounts::default();
    let mut integer_counts = [0; MOpcode::ALL.len()];
    for fact in &output.trace.facts {
        match preprocessing.statics().bytecode.bytecode().rows()[fact.bytecode_index as usize].mode
        {
            Some(Mode::Gf(i)) => counts.gf[usize::from(i)] += 1,
            Some(Mode::Cl(i)) => counts.carryless[usize::from(i)] += 1,
            Some(Mode::Mul(opcode)) => integer_counts[opcode as usize] += 1,
            None => {}
        }
    }
    let mut straddles = [0; RecordType::STRADDLE_CLASSES];
    for straddle in &output.trace.straddles {
        let class = RecordType::straddle(straddle.pair)
            .and_then(RecordType::straddle_index)
            .unwrap();
        straddles[class] += 1;
    }
    let flavours = output
        .trace
        .ports
        .iter()
        .filter_map(|record| match record.call {
            PortCall::Keccak(call) => Some(call),
            PortCall::Bigint(_) => None,
        })
        .collect::<Vec<_>>();
    for &call in &flavours {
        counts.keccak[KeccakPartition::of(call).index()] += 1;
    }
    let records = counts
        .declare(
            &integer_counts,
            &Default::default(),
            &straddles,
            &CapacityPolicy::default(),
        )
        .unwrap();
    let log_t = requested_log_t.unwrap_or(unpadded_log_t);
    assert!(
        log_t >= unpadded_log_t,
        "requested trace is shorter than the real guest execution"
    );
    if log_t > unpadded_log_t {
        let stall = CycleFacts::stall(preprocessing.bytecode(), output.trace.final_pc()).unwrap();
        output.trace.facts.resize(1usize << log_t, stall);
    }
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let checked = CheckedInputs::of_record_header(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
        log_k_ram,
        records,
        output.trace.final_pc(),
        false,
    )
    .unwrap();
    let exponents = checked.families().exponents();
    let witness = BinaryJoltWitness::from_captured_facts(
        checked.layout().clone(),
        preprocessing.statics().bytecode.clone(),
        &output.trace.facts,
        preprocessing.initial_ram(&checked),
        &statement.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        output.trace.precompile_records,
        Some(&output.trace.gf_pairs),
    )
    .unwrap();
    Prepared {
        preprocessing,
        statement,
        witness,
        flavours,
        exponents,
        unpadded_log_t,
        ports: output.trace.ports,
        facts: output.trace.facts,
        straddles: output.trace.straddles,
    }
}
