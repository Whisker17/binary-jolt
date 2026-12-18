use std::{collections::BTreeMap, time::Instant};

use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::admission::{descriptor::rows, DescriptorPolicy};
use binary_jolt_verifier::{
    admission::{descriptor::RegistrationDescriptor, Admission},
    program::{MachineConfig, ProgramMode},
    proof::inspect,
    statement::{CheckedInputs, Statement},
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    workload::{Profile, Workload},
    BenchResult,
};

pub(super) const TIMER_DEFINITIONS: &str = "preprocess=ELF preprocess and prover preprocessing; trace_adapt=guest execution and adaptation; witness=checked inputs and witness replay; prove=optimized CPU prove call; decode=statement-bound header admission; verify=complete proof bytes through acceptance";

#[derive(Deserialize, Serialize)]
pub(super) struct Measurement {
    pub metrics: Metrics,
    pub guest_elf_sha256: String,
    pub guest_input_sha256: String,
    pub admission: AdmissionTier,
}

#[derive(Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(super) enum AdmissionTier {
    Unregistered,
    Production,
    Provisional,
    Fixture,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Metrics {
    pub guest: String,
    pub configuration: String,
    pub configuration_mask: u16,
    pub program_mode: String,
    pub descriptor: Option<String>,
    pub iterations: u32,
    pub trace_cycles: usize,
    pub log_t: u8,
    pub padded_cycles: usize,
    pub log_k_ram: u8,
    pub unaligned_accesses: u64,
    pub slow_path_cycles: u64,
    pub port_calls: BTreeMap<String, usize>,
    pub preprocess_ns: u128,
    pub trace_adapt_ns: u128,
    pub witness_ns: u128,
    pub prove_ns: u128,
    pub decode_ns: u128,
    pub verify_ns: u128,
    pub proof_bytes: usize,
    pub proof_sha256: String,
    pub verified: bool,
}

impl Profile {
    pub(super) fn check_features(self) -> BenchResult<()> {
        if !cfg!(feature = "test-utils")
            && matches!(
                self,
                Self::Rv64im | Self::AllFeaturesFixture | Self::AllOnBenchmark
            )
        {
            return Err(format!("--profile {self} requires --features test-utils").into());
        }
        Ok(())
    }

    fn admission(self) -> AdmissionTier {
        match self {
            Self::InputLoop | Self::Rv64iPublic => AdmissionTier::Unregistered,
            Self::AllFeaturesProduction => AdmissionTier::Production,
            Self::Rv64im | Self::AllOnBenchmark => AdmissionTier::Provisional,
            Self::AllFeaturesFixture => AdmissionTier::Fixture,
        }
    }
}

impl Workload {
    fn caller_row(self) -> BenchResult<Option<(RegistrationDescriptor, Admission)>> {
        #[cfg(feature = "test-utils")]
        {
            let configuration = self.configuration();
            let row = match self.profile {
                Profile::Rv64im | Profile::AllOnBenchmark => rows::benchmark(configuration, 2)?,
                Profile::AllFeaturesFixture => rows::fixture(configuration, 2)?,
                Profile::InputLoop | Profile::Rv64iPublic | Profile::AllFeaturesProduction => {
                    return Ok(None);
                }
            };
            let log_t = self.exponent.get();
            let allowed = row.fields().sizes.trace_bits;
            if allowed & (1_u64 << log_t) == 0 {
                return Err(format!(
                    "log T {log_t} is outside descriptor limits for {}",
                    self.profile
                )
                .into());
            }
            let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
            Ok(Some((row, admission)))
        }
        #[cfg(not(feature = "test-utils"))]
        {
            self.profile.check_features()?;
            let row = rows::fixture(self.configuration(), 1 << self.mode() as u8)?;
            let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
            Ok(Some((row, admission)))
        }
    }

    pub(super) fn measure(self) -> BenchResult<Measurement> {
        let row = self.caller_row()?;
        let guest = self.guest()?;
        let configuration = self.configuration();
        let mode = self.mode();
        let decode = DecodeMode::Strict;
        let machine = MachineConfig {
            program: mode,
            ..MachineConfig::default()
        };

        let started = Instant::now();
        let program =
            preprocess_with_configuration(&guest.elf, guest.memory, decode, configuration)?;
        let descriptor = row.as_ref().map(|(row, _)| row.digest());
        let preprocessing = match row {
            Some((row, admission)) => ProverPreprocessing::<WhirBits>::new_descriptor(
                program.bytecode,
                program.image.clone(),
                machine,
                (),
                row.digest(),
                &admission,
                program.entry_pc,
            )?,
            #[cfg(not(feature = "test-utils"))]
            None => return Err("a release benchmark requires a registered descriptor".into()),
            #[cfg(feature = "test-utils")]
            None => ProverPreprocessing::<WhirBits>::new(
                program.bytecode,
                program.image.clone(),
                machine,
                (),
                program.entry_pc,
            )?,
        };
        let preprocess_ns = started.elapsed().as_nanos();
        let metadata = preprocessing.verifier().program().metadata();
        let mut memory = program.memory_config;
        let committed_image_end = if mode == ProgramMode::Committed {
            let image_words = 1_u64
                .checked_shl(u32::try_from(metadata.geometry.log_image_words())?)
                .ok_or("program image width overflow")?;
            let image_end = metadata
                .image_start
                .checked_add(image_words)
                .ok_or("program image end overflow")?;
            let ram_start = RAM_START_ADDRESS
                .checked_sub(metadata.lowest_address)
                .ok_or("program RAM base is below the lowest address")?
                / 8;
            let image_bytes = image_end
                .checked_sub(ram_start)
                .and_then(|words| words.checked_mul(8))
                .ok_or("program image does not fit in RAM")?;
            memory = MemoryConfig {
                program_size: Some(memory.program_size.unwrap_or(0).max(image_bytes)),
                ..memory
            };
            Some(image_end - 1)
        } else {
            None
        };

        let started = Instant::now();
        let traced = trace_adapt(
            &guest.elf,
            &guest.input,
            &memory,
            decode,
            preprocessing.bytecode(),
            &program.image,
            program.entry_pc,
        )?;
        let trace_adapt_ns = started.elapsed().as_nanos();
        let trace_cycles = traced.dimensions.trace_length;
        let mut execution = traced.trace;
        if execution.facts.len() != self.exponent.cycles() {
            return Err(format!(
                "requested log T {} ({} padded cycles), got {} padded cycles from {trace_cycles} executed cycles",
                self.exponent.get(), self.exponent.cycles(), execution.facts.len()
            ).into());
        }
        if traced.device.panic || traced.device.outputs != guest.output {
            return Err(format!(
                "{} guest output mismatch or panic: {:?}",
                guest.name, traced.device.outputs
            )
            .into());
        }
        let statement = Statement {
            continuation: None,
            device: traced.device,
        };
        let log_k_ram = committed_image_end.map_or(execution.log_K_ram, |last| {
            execution.log_K_ram.max(last.bit_width() as u8)
        });
        let mut port_calls = BTreeMap::new();
        for cycle in &execution.ports {
            *port_calls.entry(format!("{:?}", cycle.call)).or_insert(0) += 1;
        }
        let unaligned_accesses = execution.unaligned_accesses;
        let slow_path_cycles = execution.slow_path_cycles;

        let started = Instant::now();
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            self.exponent,
            log_k_ram,
            execution.final_pc(),
        )?;
        let initial_ram = preprocessing.initial_ram(&checked);
        let witness = BinaryJoltWitness::from_facts_with_port_records(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &execution.facts,
            initial_ram,
            &statement.device.memory_layout,
            &execution.ports,
            &execution.straddles,
            execution.precompile_records.take(),
        )?;
        let witness_ns = started.elapsed().as_nanos();
        drop(execution);

        let backend = BinaryJoltBackend::optimized();
        let started = Instant::now();
        let bytes = prove(&preprocessing, &statement, &witness, &backend)?;
        let prove_ns = started.elapsed().as_nanos();
        let verifier = preprocessing.verifier();
        let admission = if configuration.m() && !configuration.xbigint() {
            ByteAdmission::Integer
        } else {
            ByteAdmission::Execution
        };
        let started = Instant::now();
        verify(VerifyRequest::bytes(
            verifier,
            &statement,
            &bytes,
            admission,
            Single::default(),
        ))?;
        let verify_ns = started.elapsed().as_nanos();

        let started = Instant::now();
        let _ = std::hint::black_box(inspect(&bytes, verifier, &statement)?);
        let decode_ns = started.elapsed().as_nanos();

        Ok(Measurement {
            guest_elf_sha256: sha256(&guest.elf),
            guest_input_sha256: sha256(&guest.input),
            admission: self.profile.admission(),
            metrics: Metrics {
                guest: guest.name.to_owned(),
                configuration: configuration.to_string(),
                configuration_mask: configuration.mask(),
                program_mode: format!("{mode:?}"),
                descriptor: descriptor.map(|digest| format!("{digest:?}")),
                iterations: self.iterations,
                trace_cycles,
                log_t: self.exponent.get(),
                padded_cycles: self.exponent.cycles(),
                log_k_ram,
                unaligned_accesses,
                slow_path_cycles,
                port_calls,
                preprocess_ns,
                trace_adapt_ns,
                witness_ns,
                prove_ns,
                decode_ns,
                verify_ns,
                proof_bytes: bytes.len(),
                proof_sha256: sha256(&bytes),
                verified: true,
            },
        })
    }
}

fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
