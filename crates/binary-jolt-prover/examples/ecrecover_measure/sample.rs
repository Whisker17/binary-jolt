#![expect(non_snake_case, reason = "uses the protocol's dimension names")]
use super::{call_counts, check_calls, checked_key, Arm, CallCounts};
use crate::{input, memory_config, process, signature, to_hex, Result};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{ChunkBuilder, ChunkWitness},
    plane::BinaryJoltWitness,
    prover::{self, ProverPreprocessing},
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution, Program};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest},
        Admission,
    },
    continuation::Role,
    program::MachineConfig,
    proof::inspect,
    statement::{CheckedInputs, Statement},
    verifier::{verify, Chunk, VerifyRequest},
    whir::WhirBits,
};
use common::constants::RAM_START_ADDRESS;
use serde_json::json;
use std::time::Instant;

pub(crate) fn sample(arm: Arm, elf: &[u8]) -> Result<()> {
    Recovery::run(arm, elf, Sample::Single)
}

pub(crate) fn sample_chunks(arm: Arm, elf: &[u8], log_T: u8) -> Result<()> {
    Recovery::run(arm, elf, Sample::Chunks { log_T })
}

struct Recovery {
    arm: Arm,
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    trace: Execution,
    counts: CallCounts,
    cycles: usize,
    image_end: u64,
}

#[derive(Clone, Copy)]
enum Sample {
    Single,
    Chunks { log_T: u8 },
}

impl Recovery {
    fn run(arm: Arm, elf: &[u8], sample: Sample) -> Result<()> {
        let descriptor = match (arm, sample) {
            (Arm::Software, Sample::Single) => rows::benchmark(arm.configuration(), 1)?,
            (_, Sample::Chunks { .. }) | (Arm::Precompile, Sample::Single) => {
                rows::fixture(arm.configuration(), 1)?
            }
        };
        // A fixture row stands in until this workload has a provisional row (bytes would change).
        let admission = Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode())?;
        let recovery = Self::prepare(arm, elf, descriptor.digest(), &admission, sample)?;
        match sample {
            Sample::Single => recovery.prove_single(),
            Sample::Chunks { log_T } => recovery.prove_chunks(log_T),
        }
    }

    fn prepare(
        arm: Arm,
        elf: &[u8],
        digest: DescriptorDigest,
        admission: &Admission,
        sample: Sample,
    ) -> Result<Self> {
        let Program {
            mut bytecode,
            image,
            entry_pc,
            mut memory_config,
        } = preprocess_with_configuration(
            elf,
            memory_config(),
            DecodeMode::Strict,
            arm.configuration(),
        )?;
        if matches!(sample, Sample::Chunks { .. }) && bytecode.configuration().ap() {
            bytecode = bytecode.with_continuations()?;
        }
        let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
            bytecode,
            image,
            MachineConfig::default(),
            (),
            digest,
            admission,
            entry_pc,
        )?;
        let metadata = preprocessing.verifier().program().metadata();
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        memory_config.program_size = Some(
            memory_config
                .program_size
                .unwrap_or(0)
                .max(8 * (image_end - ram_start)),
        );
        let output = trace_adapt(
            elf,
            &input(&signature()),
            &memory_config,
            DecodeMode::Strict,
            preprocessing.bytecode(),
            &preprocessing.image(),
            entry_pc,
        )?;
        checked_key(&output)?;
        let counts = call_counts(preprocessing.bytecode(), &output)?;
        check_calls(arm, &counts)?;
        Ok(Self {
            arm,
            preprocessing,
            statement: Statement {
                continuation: None,
                device: output.device,
            },
            trace: output.trace,
            counts,
            cycles: output.dimensions.trace_length,
            image_end,
        })
    }

    #[expect(clippy::print_stdout, reason = "one JSON record per proof sample")]
    fn prove_single(self) -> Result<()> {
        let Self {
            arm,
            preprocessing,
            statement,
            mut trace,
            counts,
            cycles,
            image_end,
        } = self;
        let log_K_ram = trace.log_K_ram.max((image_end - 1).bit_width() as u8);
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(trace.log_T()))?,
            log_K_ram,
            trace.final_pc(),
        )?;
        let witness = BinaryJoltWitness::from_facts_with_port_records(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &trace.facts,
            preprocessing.initial_ram(&checked),
            &statement.device.memory_layout,
            &trace.ports,
            &trace.straddles,
            trace.precompile_records.take(),
        )?;
        drop(trace);
        let stats = measure_proof(&preprocessing, &statement, &witness)?;
        println!(
            "{}",
            json!({
                "arm": arm.name(),
                "cycles": cycles,
                "outside_bigint_cycles": cycles - counts.cycles,
                "bigint_cycles": counts.cycles,
                "m_records": counts.m,
                "mulmod": counts.mulmod,
                "invmod": counts.invmod,
                "log_T": checked.log_T(),
                "prove_s": stats.prove_s,
                "decode_s": stats.decode_s,
                "verify_s": stats.verify_s,
                "proof_bytes": stats.proof_bytes,
                "peak_rss_bytes": process::peak_rss()?,
                "output": to_hex(&statement.device.outputs),
            })
        );
        Ok(())
    }

    fn prove_chunks(mut self, log_T: u8) -> Result<()> {
        let capacity = 1_usize
            .checked_shl(u32::from(log_T))
            .ok_or("chunk trace exponent exceeds the host word size")?;
        if self.cycles <= capacity {
            return Err("chunk size would produce a Single proof".into());
        }
        let trace_exponent = TraceExponent::try_from(u64::from(log_T))?;
        let parameters = self.preprocessing.registered_parameters()?;
        let mut builder = ChunkBuilder::new(
            &self.preprocessing,
            &self.statement,
            trace_exponent,
            None,
            &parameters,
        )?
        .with_supplied_records(self.trace.precompile_records.take().unwrap_or_default());
        builder.queue_ports(&self.trace.ports, &self.trace.straddles)?;
        let (mut facts, padding) = self
            .trace
            .facts
            .split_at_checked(self.cycles)
            .ok_or("trace length exceeds adapted facts")?;
        let mut closed_cycles = 0;
        while !facts.is_empty() {
            let (chunk, rest) = builder.extend(facts)?;
            facts = rest;
            if let Some(chunk) = chunk {
                let cycles = chunk
                    .statement
                    .continuation
                    .as_ref()
                    .and_then(|continuation| continuation.t_c())
                    .ok_or("missing nonterminal chunk boundary")?
                    as usize;
                self.report_chunk(&chunk, cycles)?;
                if matches!(self.arm, Arm::Software) {
                    return Ok(());
                }
                closed_cycles += cycles;
            }
        }
        let last = match padding.first() {
            Some(&stall) => builder.finish_with_stall(stall)?,
            None => builder.finish()?,
        };
        if last.statement.device.outputs != self.statement.device.outputs {
            return Err("Last chunk output differs from the recovery vector".into());
        }
        self.report_chunk(&last, self.cycles - closed_cycles)
    }

    #[expect(clippy::print_stdout, reason = "one JSON record per verified chunk")]
    fn report_chunk(&self, chunk: &ChunkWitness, cycles: usize) -> Result<()> {
        let continuation = chunk
            .statement
            .continuation
            .as_ref()
            .ok_or("missing chunk role")?;
        let role = match continuation.role() {
            Role::First => "First",
            Role::Middle => "Middle",
            Role::Last => "Last",
            Role::Single => return Err("expected a continuation chunk".into()),
        };
        let stats = measure_proof(&self.preprocessing, &chunk.statement, &chunk.witness)?;
        let m_records = chunk
            .witness
            .integer_records()
            .map_or(0, |records| records.counts().iter().sum());
        println!(
            "{}",
            json!({
                "arm": self.arm.name(),
                "chunk": continuation.index(),
                "role": role,
                "cycles": cycles,
                "log_T": chunk.witness.trace_exponent()?.get(),
                "log_K_ram": chunk.witness.layout().log_K_ram(),
                "log_K_bytecode": chunk.witness.layout().log_K_bytecode(),
                "m_records": m_records,
                "bigint_class_counts": stats.bigint_class_counts,
                "prove_s": stats.prove_s,
                "decode_s": stats.decode_s,
                "verify_s": stats.verify_s,
                "proof_bytes": stats.proof_bytes,
                "process_peak_rss_bytes": process::peak_rss()?,
            })
        );
        Ok(())
    }
}

struct ProofStats {
    prove_s: f64,
    decode_s: f64,
    verify_s: f64,
    proof_bytes: usize,
    bigint_class_counts: Option<Vec<u64>>,
}

fn measure_proof(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Result<ProofStats> {
    let verifier = preprocessing.verifier();
    let backend = BinaryJoltBackend::optimized();
    let prove_start = Instant::now();
    let proof = prover::prove(preprocessing, statement, witness, &backend)?;
    let prove_s = prove_start.elapsed().as_secs_f64();
    let decode_start = Instant::now();
    let header = inspect(&proof, verifier, statement)?;
    let decode_s = decode_start.elapsed().as_secs_f64();
    let verify_start = Instant::now();
    if statement.continuation.is_some() {
        let _ = verify(VerifyRequest::chunk_bytes(
            verifier,
            statement,
            &proof,
            Chunk::default(),
        ))?;
    } else {
        verify(VerifyRequest::bytes(
            verifier,
            statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))?;
    }
    let verify_s = verify_start.elapsed().as_secs_f64();
    Ok(ProofStats {
        prove_s,
        decode_s,
        verify_s,
        proof_bytes: proof.len(),
        bigint_class_counts: header
            .counts()
            .filter(|_| {
                verifier
                    .program()
                    .metadata()
                    .profile
                    .configuration()
                    .xbigint()
            })
            .map(|counts| counts.counts.to_vec()),
    })
}
