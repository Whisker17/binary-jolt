//! Trace and prove the post-quantum signature guests in `benches/guests/pq-sig`.
//!
//! `cargo run --release -p binary-jolt-prover --features test-utils --example pq_sig_measure -- trace ELF DIR`
//! `... -- prove ELF DIR` proves and verifies one advised Single run and prints one JSON record.
//! `... -- profile ELF DIR` prints `pc count` for every executed instruction, for joining with a disassembly.
//! `DIR` holds `input.bin` (public claims), `advice.bin` (untrusted signatures), and `expected.bin` (digest),
//! as `pq-sig-inputs` writes them. The run uses the smaller I/O region that holds them: 8 MiB for `lean-agg.elf` and
//! the SLH-DSA guests, 64 MiB for `lean-agg-large.elf`.
//! `PQ_SIG_SPANS=1` prints each prover span's time on stderr.
//! Programs run with untrusted advice under RV64IM+Zicclsm+Xkeccak (configuration mask 19), or under the configuration
//! that `--configuration-mask MASK` names. The registration row is admitted under the release policy, or under the
//! test policy with `--experimental`; `admission`, `configuration_mask` and `descriptor_row` in the record name them.
#![expect(non_snake_case, reason = "uses the protocol's dimension names")]

#[path = "../benches/support/peak_rss.rs"]
mod process;

use binary_jolt_arith::Configuration;
use binary_jolt_isa::{DecodeMode, PortFixture};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    optimized::source::SourcePreparation,
    plane::BinaryJoltWitness,
    prover::{self, CpuBackend, ProverPreprocessing},
};
use binary_jolt_trace::Execution;
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::{
    admission::{
        descriptor::{
            rows::{self, RV64IM_ZICCLSM_XKECCAK},
            DomainError, RegistrationDescriptor,
        },
        Admission, AdmissionError, DescriptorPolicy,
    },
    advice::AdviceRegion,
    statement::{CheckedInputs, Statement, TraceExponent},
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_program::execution::{JoltProgram, TraceInputs, TraceOutput};
use serde_json::json;
use std::collections::BTreeMap;
use std::{error::Error, path::Path, result::Result as StdResult, time::Instant};
use tracing_subscriber::fmt::format::FmtSpan;

type Result<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

/// The guests' I/O contract (`guest/src/runtime.rs`): an `io`-byte padded I/O region that ends at
/// `RAM_START_ADDRESS`, holding `io / 2` untrusted-advice bytes, `io / 16` public-input bytes, and a 32-byte digest.
const IO_REGIONS: [u64; 2] = [8 << 20, 64 << 20];

#[derive(Clone, Copy)]
struct Io(u64);

impl Io {
    /// The smallest region whose capacities hold the input and advice with the guest's 16 bytes of slack.
    fn fitting(input: &[u8], advice: &[u8]) -> Result<Self> {
        IO_REGIONS
            .into_iter()
            .map(Self)
            .find(|io| {
                input.len() as u64 + 16 <= io.input_capacity()
                    && advice.len() as u64 + 16 <= io.advice_capacity()
            })
            .ok_or_else(|| "input or advice exceeds the largest guest I/O region".into())
    }

    fn advice_capacity(self) -> u64 {
        self.0 / 2
    }

    fn input_capacity(self) -> u64 {
        self.0 / 16
    }

    fn advice_start(self) -> u64 {
        RAM_START_ADDRESS - self.0
    }

    fn input_start(self) -> u64 {
        self.advice_start() + self.advice_capacity()
    }

    fn output_start(self) -> u64 {
        self.input_start() + self.input_capacity()
    }

    fn memory_config(self) -> MemoryConfig {
        MemoryConfig {
            max_input_size: self.input_capacity(),
            max_output_size: 32,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: self.advice_capacity(),
            stack_size: 65_536,
            heap_size: 0,
            program_size: None,
        }
    }
}

fn main() -> Result<()> {
    if std::env::var_os("PQ_SIG_SPANS").is_some() {
        tracing_subscriber::fmt()
            .with_span_events(FmtSpan::CLOSE)
            .with_writer(std::io::stderr)
            .init();
    }
    let mut args = std::env::args().skip(1);
    let mut experimental = false;
    let mut configuration = RV64IM_ZICCLSM_XKECCAK;
    let mut positional = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--experimental" => experimental = true,
            "--configuration-mask" => {
                let mask = args
                    .next()
                    .ok_or("--configuration-mask needs a value")?
                    .parse()?;
                configuration = Configuration::from_mask(mask)
                    .ok_or_else(|| format!("configuration mask {mask} is out of range"))?;
            }
            _ => positional.push(arg),
        }
    }
    let [command, elf, dir] = positional.as_slice() else {
        return Err(
            "usage: pq_sig_measure <trace|prove|profile> ELF DIR [--experimental] \
                    [--configuration-mask MASK]"
                .into(),
        );
    };
    let elf = std::fs::read(elf)?;
    let dir = Path::new(dir);
    let input = std::fs::read(dir.join("input.bin"))?;
    let advice = std::fs::read(dir.join("advice.bin"))?;
    let expected = std::fs::read(dir.join("expected.bin"))?;
    let prepared = prepare(
        &elf,
        Io::fitting(&input, &advice)?,
        configuration,
        experimental,
    )?;
    match command.as_str() {
        "trace" => trace(&prepared, &elf, &input, &advice, &expected),
        "prove" => prove(&prepared, &elf, &input, &advice, &expected),
        "profile" => profile(&prepared, &elf, &input, &advice, &expected),
        _ => Err(format!("unknown command {command}").into()),
    }
}

struct Prepared {
    configuration: Configuration,
    admission: &'static str,
    row: &'static str,
    trace_bits: u64,
    preprocessing: ProverPreprocessing<WhirBits>,
    memory_config: MemoryConfig,
    protected: ProtectedWords,
    entry_pc: u64,
    image_end: u64,
}

type RowConstructor = fn(Configuration) -> StdResult<RegistrationDescriptor, DomainError>;

/// Advice rows in the order the driver tries them, each with whether an uncertified continuation profile passes to the
/// next row. For mask 19 the continuation-advice benchmark row admits traces through log T 28, but release admission
/// refuses it because no continuation profile is certified for that mask, and the advice fixture row is certified
/// through log T 24. Mask 63 has only the production block row.
const ADVICE_ROWS: [(&str, RowConstructor, bool); 3] = [
    (
        "continuation_advice_benchmark",
        rows::continuation_advice_benchmark,
        true,
    ),
    ("advice_fixture", rows::advice_fixture, false),
    ("scoped_eth_block", rows::scoped_eth_block, false),
];

/// The errors with which the row constructors reject a configuration outside their domain.
fn rejects_configuration(error: &DomainError) -> bool {
    matches!(
        error,
        DomainError::NotAdmitted
            | DomainError::Context("named registration configuration or program mode")
    )
}

/// Registers the first row that applies to `configuration`. Any error other than an unsupported configuration, or an
/// uncertified continuation profile where the row allows it, stops the run.
fn admit(
    policy: DescriptorPolicy,
    configuration: Configuration,
) -> Result<(Admission, &'static str)> {
    let mut passed = Vec::new();
    for (name, row, uncertified_passes) in ADVICE_ROWS {
        let row = match row(configuration) {
            Ok(row) => row,
            Err(error) if rejects_configuration(&error) => {
                passed.push(format!("{name}: {error:?}"));
                continue;
            }
            Err(error) => return Err(format!("{name}: {error}").into()),
        };
        match Admission::admit(policy, &row.encode()) {
            Ok(admission) => return Ok((admission, name)),
            Err(AdmissionError::ContinuationNotCertified) if uncertified_passes => {
                passed.push(format!("{name}: ContinuationNotCertified"));
            }
            Err(error) => return Err(format!("{name}: {error}").into()),
        }
    }
    Err(format!(
        "no advice row is admitted for configuration mask {}: {}",
        configuration.mask(),
        passed.join("; ")
    )
    .into())
}

fn prepare(
    elf: &[u8],
    io: Io,
    configuration: Configuration,
    experimental: bool,
) -> Result<Prepared> {
    let (policy, admission_name) = if experimental {
        (DescriptorPolicy::experimental(), "experimental")
    } else {
        (DescriptorPolicy::release(), "release")
    };
    let (admission, row) = admit(policy, configuration)?;
    let trace_bits = admission.selected_row().fields().sizes.trace_bits;
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        elf,
        io.memory_config(),
        DecodeMode::Strict,
        (),
        false,
        configuration,
        &admission,
    )?;
    let (image, mut memory_config, protected) = admitted.into_parts();
    let entry_pc = image.entry_address;
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
    memory_config.program_size = Some(
        memory_config
            .program_size
            .unwrap_or(0)
            .max(8 * (image_end - ram_start)),
    );
    let layout = MemoryLayout::try_new(&memory_config)?;
    if (
        layout.untrusted_advice_start,
        layout.input_start,
        layout.output_start,
    ) != (io.advice_start(), io.input_start(), io.output_start())
    {
        return Err(format!(
            "guest I/O layout mismatch: advice={:#x} input={:#x} output={:#x}",
            layout.untrusted_advice_start, layout.input_start, layout.output_start
        )
        .into());
    }
    Ok(Prepared {
        configuration,
        admission: admission_name,
        row,
        trace_bits,
        preprocessing,
        memory_config,
        protected,
        entry_pc,
        image_end,
    })
}

impl Prepared {
    fn check_admitted(&self, log_T: u8) -> Result<()> {
        if (self.trace_bits >> log_T) & 1 == 0 {
            return Err(format!(
                "log T {log_T} is outside the trace domain of the {} row under {} admission",
                self.row, self.admission
            )
            .into());
        }
        Ok(())
    }

    fn timed_trace(
        &self,
        elf: &[u8],
        input: &[u8],
        advice: &[u8],
    ) -> Result<(TraceOutput<Execution>, f64)> {
        let start = Instant::now();
        let bytecode = self.preprocessing.bytecode();
        let image = self.preprocessing.image();
        let memory = MemoryLayout::try_new(&self.memory_config)?;
        let backend = SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict)
            .with_protected_words(self.protected.clone())
            .with_program_end_limit(memory.stack_end);
        let fixture = PortFixture::new(bytecode.configuration().source_profile())
            .ok_or("missing Keccak port fixture")?;
        let program =
            JoltProgram::from_elf_bytes_with_profile(elf.to_vec(), fixture.profile().base_isa());
        let inputs = TraceInputs::new(
            input.to_vec(),
            advice.to_vec(),
            Vec::new(),
            self.memory_config,
        );
        let output = Execution::trace_ports_with_straddles(
            &backend,
            &program,
            inputs,
            fixture,
            bytecode,
            &image,
            self.entry_pc,
        )?;
        let (mut execution, ports, straddles) = output.trace;
        execution.ports = ports;
        execution.straddles = straddles;
        let traced = TraceOutput::with_dimensions(
            output.dimensions,
            execution,
            output.device,
            output.final_memory,
            output.advice_tape,
        );
        Ok((traced, start.elapsed().as_secs_f64()))
    }
}

fn advice_ram_words(advice: &[u8], start_word: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
    advice
        .chunks(8)
        .zip(start_word..)
        .filter_map(|(bytes, index)| {
            let mut lane = [0u8; 8];
            lane[..bytes.len()].copy_from_slice(bytes);
            let word = u64::from_le_bytes(lane);
            (word != 0).then_some((index, word))
        })
}

#[expect(clippy::print_stdout, reason = "one JSON record per run")]
fn trace(
    prepared: &Prepared,
    elf: &[u8],
    input: &[u8],
    advice: &[u8],
    expected: &[u8],
) -> Result<()> {
    let (output, trace_s) = prepared.timed_trace(elf, input, advice)?;
    check_output(&output.device.outputs, output.device.panic, expected)?;
    prepared.check_admitted(output.trace.log_T())?;
    println!(
        "{}",
        json!({
            "admission": prepared.admission,
            "configuration_mask": prepared.configuration.mask(),
            "descriptor_row": prepared.row,
            "cycles": output.dimensions.trace_length,
            "log_T": output.trace.log_T(),
            "log_K_ram": output.trace.log_K_ram,
            "keccak_calls": output.trace.ports.len(),
            "straddle_calls": output.trace.straddles.len(),
            "public_input_bytes": input.len(),
            "advice_bytes": advice.len(),
            "trace_s": trace_s,
            "peak_rss_bytes": process::peak_rss()?,
        })
    );
    Ok(())
}

#[expect(clippy::print_stdout, reason = "one line per executed PC")]
fn profile(
    prepared: &Prepared,
    elf: &[u8],
    input: &[u8],
    advice: &[u8],
    expected: &[u8],
) -> Result<()> {
    let (output, _) = prepared.timed_trace(elf, input, advice)?;
    check_output(&output.device.outputs, output.device.panic, expected)?;
    let rows = prepared.preprocessing.bytecode().rows();
    let mut counts = BTreeMap::<u64, u64>::new();
    for fact in &output.trace.facts[..output.trace.source_rows] {
        let row = rows
            .get(fact.bytecode_index as usize)
            .ok_or("bytecode index out of range")?;
        *counts.entry(row.pc).or_default() += 1;
    }
    for (pc, count) in counts {
        println!("{pc:x} {count}");
    }
    Ok(())
}

#[expect(clippy::print_stdout, reason = "one JSON record per proof sample")]
fn prove(
    prepared: &Prepared,
    elf: &[u8],
    input: &[u8],
    advice: &[u8],
    expected: &[u8],
) -> Result<()> {
    let (mut output, trace_s) = prepared.timed_trace(elf, input, advice)?;
    check_output(&output.device.outputs, output.device.panic, expected)?;
    prepared.check_admitted(output.trace.log_T())?;
    // Untrusted advice is committed via WHIR rather than carried in the public statement.
    output.device.untrusted_advice.clear();
    let cycles = output.dimensions.trace_length;
    let mut trace = output.trace;
    let keccak_calls = trace.ports.len();
    let straddle_calls = trace.straddles.len();
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let start = Instant::now();
    let log_K_ram = trace
        .log_K_ram
        .max((prepared.image_end - 1).bit_width() as u8)
        .max(prepared.configuration.min_log_ram() as u8);
    let checked = CheckedInputs::of_statement(
        prepared.preprocessing.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(trace.log_T()))?,
        log_K_ram,
        trace.final_pc(),
    )?;
    let region = AdviceRegion::new(&statement.device.memory_layout, advice.len() as u64)?;
    let mut initial_ram = prepared.preprocessing.initial_ram(&checked);
    initial_ram.extend(advice_ram_words(advice, region.start_word()));
    initial_ram.sort_unstable_by_key(|&(index, _)| index);
    let witness = BinaryJoltWitness::from_facts_with_port_records(
        checked.layout().clone(),
        prepared.preprocessing.shared_bytecode().clone(),
        &trace.facts,
        initial_ram,
        &statement.device.memory_layout,
        &trace.ports,
        &trace.straddles,
        trace.precompile_records.take(),
    )?;
    drop(trace);
    let witness_s = start.elapsed().as_secs_f64();
    let verifier = prepared.preprocessing.verifier();
    let start = Instant::now();
    let bytes = prover::prove_with_untrusted_advice_in(
        &prepared.preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        advice,
        SourcePreparation::Cpu,
    )?;
    let prove_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let verified_advice_bytes =
        verify(VerifyRequest::required_bytes(verifier, &statement, &bytes))?;
    if verified_advice_bytes != advice.len() as u64 {
        return Err(format!(
            "verified advice length {verified_advice_bytes} differs from {}",
            advice.len()
        )
        .into());
    }
    let verify_s = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({
            "admission": prepared.admission,
            "configuration_mask": prepared.configuration.mask(),
            "descriptor_row": prepared.row,
            "cycles": cycles,
            "log_T": checked.log_T(),
            "log_K_ram": log_K_ram,
            "keccak_calls": keccak_calls,
            "straddle_calls": straddle_calls,
            "public_input_bytes": input.len(),
            "advice_bytes": advice.len(),
            "advice_log_words": region.log_words(),
            "threads": rayon::current_num_threads(),
            "trace_s": trace_s,
            "witness_s": witness_s,
            "prove_s": prove_s,
            "verify_s": verify_s,
            "proof_bytes": bytes.len(),
            "peak_rss_bytes": process::peak_rss()?,
        })
    );
    Ok(())
}

fn check_output(outputs: &[u8], panic: bool, expected: &[u8]) -> Result<()> {
    if panic || outputs != expected {
        return Err(
            format!("guest output {outputs:02x?} (panic {panic}) is not {expected:02x?}").into(),
        );
    }
    Ok(())
}
