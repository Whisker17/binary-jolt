//! Generate with `--prepared-context make DIR empty|live WORDS` and replay saved
//! proofs with `--prepared-context replay DIR`. Use `make-release` and
//! `replay-release` for the same descriptor under release admission. Each
//! sample measures byte verification and a separate decode at log T 22.
//! Use WORDS=0 for the small program or 431947 for the block-sized bytecode table.
//! The live input executes 317635 MUL and 291723 MULHU records in the same ELF.
use super::{asm, BenchError};
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::admission::DescriptorPolicy;

use binary_jolt_verifier::verifier::{ByteAdmission, Single};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission},
    advice::AdvicePolicy,
    key::ProgramKey,
    preprocessing::VerifierPreprocessing,
    program::{MachineConfig, ProgramMode},
    proof::{admit_integer, inspect, stream::ProofReads},
    statement::{CheckedInputs, Statement},
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig},
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    hint::black_box,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[derive(Clone, Copy)]
enum Policy {
    Benchmark,
    Release,
}

impl Policy {
    fn name(self) -> &'static str {
        match self {
            Self::Benchmark => "benchmark",
            Self::Release => "release",
        }
    }

    fn admit(self, descriptor: &[u8]) -> Result<Admission, BenchError> {
        let policy = match self {
            Self::Benchmark => DescriptorPolicy::experimental(),
            Self::Release => DescriptorPolicy::release(),
        };
        Ok(Admission::admit(policy, descriptor)?)
    }
}

struct Fixture {
    guest: String,
    mode: String,
    extent: u64,
    log_k: usize,
    log_t: u8,
    log_ram: u8,
    capacities: [u64; MOpcode::ALL.len()],
    final_pc: u64,
    entry_pc: u64,
    device: JoltDevice,
    counts: [u64; MOpcode::ALL.len()],
}

impl Fixture {
    fn read(dir: &Path, policy: Policy) -> Result<(Self, String), BenchError> {
        let mut data: Value = serde_json::from_slice(&fs::read(dir.join("fixture.json"))?)?;
        let recorded = data
            .as_object_mut()
            .ok_or("expected fixture object")?
            .remove("policy");
        if recorded.as_ref().map_or(Some("benchmark"), Value::as_str) != Some(policy.name()) {
            return Err("prepared fixture admission policy mismatch".into());
        }
        let digest = hex::encode(Sha256::digest(serde_json::to_vec(&data)?));
        let fixture = Self {
            guest: serde_json::from_value(data["guest"].clone())?,
            mode: serde_json::from_value(data["mode"].clone())?,
            extent: serde_json::from_value(data["extent"].clone())?,
            log_k: serde_json::from_value(data["log_k"].clone())?,
            log_t: serde_json::from_value(data["log_t"].clone())?,
            log_ram: serde_json::from_value(data["log_ram"].clone())?,
            capacities: serde_json::from_value(data["capacities"].clone())?,
            final_pc: serde_json::from_value(data["final_pc"].clone())?,
            entry_pc: serde_json::from_value(data["entry_pc"].clone())?,
            device: serde_json::from_value(data["device"].clone())?,
            counts: serde_json::from_value(data["counts"].clone())?,
        };
        Ok((fixture, digest))
    }
}

fn executable(words: usize) -> Vec<u8> {
    let mut code = vec![
        0x8000_0537,
        0xfe05_051b,
        asm::ld(11, 10, 0),
        asm::srli(12, 11, 32),
        asm::slli(11, 11, 32),
        asm::srli(11, 11, 32),
        asm::addi(7, 0, -101),
        asm::addi(6, 0, 7),
    ];
    for (counter, funct3) in [(11, 0), (12, 3)] {
        code.extend([
            asm::beq(counter, 0, 4 * INSTRUCTION_BYTES as i32),
            (1 << 25) | (6 << 20) | (7 << 15) | (funct3 << 12) | (7 << 7) | 0x33,
            asm::addi(counter, counter, -1),
            asm::bne(counter, 0, -2 * INSTRUCTION_BYTES as i32),
        ]);
    }
    code.extend([asm::sd(10, 0, 8), asm::jolt_success()]);
    code.resize(words.max(code.len()), asm::addi(0, 0, 0));
    build_elf64(&code, &[], StrtabOrder::GnuLd)
}

fn make(dir: &Path, live: bool, words: usize, policy: Policy) -> Result<(), BenchError> {
    let configuration = Configuration::RV64I.with(Addon::M);
    let input = if live {
        (291_723_u64 << 32) + 317_635
    } else {
        0
    };
    let elf = executable(words);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 4096,
        program_size: None,
    };
    let program = preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration)?;
    let entry_pc = program.entry_pc;
    let extent = program.bytecode.extent();
    let log_k = program.bytecode.log_K();
    let memory = program.memory_config;
    let descriptor = rows::benchmark(configuration, 2)?;
    let admission = policy.admit(&descriptor.encode())?;
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..Default::default()
        },
        (),
        descriptor.digest(),
        &admission,
        program.entry_pc,
    )?;
    let meta = preprocessing.verifier().program().metadata();
    let end = meta.image_start + (1_u64 << meta.geometry.log_image_words());
    let memory = MemoryConfig {
        program_size: Some(
            memory
                .program_size
                .unwrap_or(0)
                .max(8 * (end - (RAM_START_ADDRESS - meta.lowest_address) / 8)),
        ),
        ..memory
    };
    let out = trace_adapt(
        &elf,
        &input.to_le_bytes(),
        &memory,
        DecodeMode::Strict,
        preprocessing.bytecode(),
        &preprocessing.image(),
        entry_pc,
    )?;
    if out.device.panic || out.device.outputs != [0; 8] {
        return Err("guest output mismatch".into());
    }
    let mut execution = out.trace;
    if execution.log_T() > 22 {
        return Err("trace exceeds log T 22".into());
    }
    let final_pc = execution.final_pc();
    let stall =
        CycleFacts::stall(preprocessing.bytecode(), final_pc).ok_or("guest ends at no halt")?;
    execution.facts.resize(1 << 22, stall);
    let statement = Statement {
        device: out.device,
        continuation: None,
    };
    let log_ram = execution
        .log_K_ram
        .max(u8::try_from((end - 1).bit_width())?);
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::literal::<22>(),
        log_ram,
        final_pc,
    )?;
    let witness = BinaryJoltWitness::from_facts(
        checked.layout().clone(),
        preprocessing.shared_bytecode().clone(),
        &execution.facts,
        preprocessing.initial_ram(&checked),
    )?;
    drop(execution);
    let bytes = prove(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )?;
    let native = admit_integer(
        &bytes,
        preprocessing.verifier(),
        &statement,
        AdvicePolicy::Forbid,
        None,
    )?;
    let integer = native
        .checked()
        .families()
        .integer_placement()
        .ok_or("missing integer placement")?;
    fs::create_dir_all(dir)?;
    fs::write(dir.join("proof"), &bytes)?;
    fs::write(
        dir.join("key"),
        preprocessing
            .verifier()
            .key()
            .ok_or("missing committed key")?
            .to_bytes(),
    )?;
    fs::write(dir.join("elf"), elf)?;
    let fixture = Fixture {
        guest: "multiply-loop".to_owned(),
        mode: "committed".to_owned(),
        extent,
        log_k,
        log_t: 22,
        log_ram: native.header().log_K_ram(),
        capacities: *integer.capacities(),
        final_pc,
        entry_pc,
        counts: *integer.counts(),
        device: statement.device,
    };
    let data = json!({"policy":policy.name(),"guest":fixture.guest,"mode":fixture.mode,"extent":fixture.extent,
        "log_k":fixture.log_k,"log_t":fixture.log_t,"log_ram":fixture.log_ram,
        "capacities":fixture.capacities,"final_pc":fixture.final_pc,"entry_pc":fixture.entry_pc,
        "device":fixture.device,"counts":fixture.counts});
    fs::write(dir.join("fixture.json"), serde_json::to_vec(&data)?)?;
    Ok(())
}

#[expect(
    clippy::print_stdout,
    reason = "resident benchmark worker returns JSON to its driver"
)]
fn replay(dir: &Path, policy: Policy) -> Result<(), BenchError> {
    let (fixture, fixture_sha256) = Fixture::read(dir, policy)?;
    let key_bytes = fs::read(dir.join("key"))?;
    if fixture.mode != "committed" {
        return Err("expected a committed RV64IM fixture".into());
    }
    let descriptor = rows::benchmark(Configuration::RV64I.with(Addon::M), 2)?;
    let admission = policy.admit(&descriptor.encode())?;
    let key = ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        descriptor.digest(),
        &key_bytes,
        &admission,
    )?;
    let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
    let statement = Statement {
        device: fixture.device,
        continuation: None,
    };
    let bytes = fs::read(dir.join("proof"))?;
    let admitted = admit_integer(
        &bytes,
        &preprocessing,
        &statement,
        AdvicePolicy::Forbid,
        None,
    )?;
    let integer = admitted
        .checked()
        .families()
        .integer_placement()
        .ok_or("missing integer placement")?;
    if integer.capacities() != &fixture.capacities || integer.counts() != &fixture.counts {
        return Err("prepared integer census differs from the admitted proof".into());
    }
    drop(admitted);
    let accept = || {
        verify(VerifyRequest::bytes(
            &preprocessing,
            &statement,
            black_box(&bytes),
            ByteAdmission::Integer,
            Single::default(),
        ))
    };
    let reads = ProofReads::capture(accept)?;
    let key_sha256 = hex::encode(Sha256::digest(&key_bytes));
    let descriptor_digest = hex::encode(descriptor.digest().0);
    println!("ready");
    io::stdout().flush()?;
    for line in io::stdin().lock().lines() {
        let _ = line?;
        let start = Instant::now();
        accept()?;
        let cold_ns = start.elapsed().as_nanos();
        let decode = Instant::now();
        reads.replay(black_box(&bytes), || {
            Ok(inspect(&bytes, &preprocessing, &statement)?.body_offset())
        })?;
        let decode_ns = decode.elapsed().as_nanos();
        println!(
            "{}",
            json!({"policy":policy.name(), "accepts":true,
            "fixture_sha256":fixture_sha256, "key_sha256":key_sha256,
            "descriptor_digest":descriptor_digest, "proof_bytes":bytes.len(),
            "decode_ns":decode_ns, "cold_ns":cold_ns})
        );
        io::stdout().flush()?;
    }
    Ok(())
}

pub fn run() -> Result<(), BenchError> {
    let args: Vec<_> = std::env::args()
        .skip(2)
        .filter(|arg| arg != "--bench")
        .collect();
    match args.as_slice() {
        [action, dir] if action == "replay" => replay(Path::new(dir), Policy::Benchmark),
        [action, dir] if action == "replay-release" => replay(Path::new(dir), Policy::Release),
        [action, dir, live, words]
            if matches!(action.as_str(), "make" | "make-release") && matches!(live.as_str(), "empty" | "live") =>
        {
            let policy = if action == "make-release" { Policy::Release } else { Policy::Benchmark };
            make(Path::new(dir), live == "live", words.parse()?, policy)
        }
        _ => Err("expected --prepared-context make[-release] DIR empty|live WORDS or replay[-release] DIR".into()),
    }
}
