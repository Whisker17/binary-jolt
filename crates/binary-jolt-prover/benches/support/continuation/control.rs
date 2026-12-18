//! WHIR opening control at the selected trace height.

use super::{
    asm, emit, observed,
    real_commitment::{Clock, Timed},
    BenchError,
};
use binary_jolt_arith::{Configuration, TraceExponent};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_prover::{continuation::ChunkBuilder, prover::ProverPreprocessing};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{segment::Scout, BinaryJoltProgram};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    program::{MachineConfig, ProgramMode},
    statement::Statement,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_program::execution::TraceInputs;
use serde_json::json;
use std::{
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

pub(super) fn whir_control(log_T: u8) -> Result<(), BenchError> {
    let mut words = vec![asm::auipc(2, 0), asm::addi(2, 2, -8), asm::addi(1, 0, 1)];
    let cycles = 1_usize << log_T;
    if cycles >= 16 {
        let count = ((cycles - 8) / 4) as i32;
        let high = (count + 0x800) >> 12;
        let low = count - (high << 12);
        words.extend([
            asm::lui(9, high),
            asm::addi(9, 9, low),
            asm::addi(6, 6, 1),
            asm::xor(7, 7, 6),
            asm::addi(9, 9, -1),
            asm::bne(9, 0, -3 * INSTRUCTION_BYTES as i32),
        ]);
    }
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program = preprocess_with_configuration(
        &elf,
        MemoryConfig {
            max_input_size: 16,
            max_output_size: 32,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: 1024,
            program_size: None,
        },
        DecodeMode::Strict,
        Configuration::RV64I,
    )?;
    let config = program.memory_config;
    let clock: Clock = Arc::new(Mutex::new([Duration::ZERO; 2]));
    let row = rows::benchmark(Configuration::RV64I, 1)?;
    let p = ProverPreprocessing::<Timed<WhirBits>>::admitted(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Public,
            ..MachineConfig::default()
        },
        ((), clock.clone()),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode())?,
        program.entry_pc,
    )?;
    let statement = Statement {
        device: JoltDevice {
            memory_layout: MemoryLayout::try_new(&config)?,
            ..JoltDevice::default()
        },
        continuation: None,
    };
    let source = BinaryJoltProgram::from_elf_bytes_with_profile(
        elf,
        p.bytecode().configuration().source_profile(),
    );
    let mut chunk = None;
    let _ = ChunkBuilder::new(
        &p,
        &statement,
        TraceExponent::try_from(u64::from(log_T))?,
        None,
        &Default::default(),
    )?
    .plan_execution(
        |domains, image| {
            Ok(Scout::for_program(
                &source,
                p.bytecode(),
                DecodeMode::Strict,
                None,
                TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), config),
                domains,
                image,
            )?)
        },
        |scout| {
            if scout.device() != &statement.device {
                return Err("unexpected WHIR control public I/O".into());
            }
            Ok(())
        },
        |assembler, plan| -> Result<bool, BenchError> {
            if !plan.is_terminal() {
                return Err("WHIR control exceeds requested geometry".into());
            }
            chunk = Some(assembler.build_planned(plan)?);
            Ok(true)
        },
    )?;
    let chunk = chunk.ok_or("missing WHIR control witness")?;
    let (proof, _, proof_s) = observed(&p, &chunk.statement, &chunk.witness, None)?;
    verify(VerifyRequest::bytes(
        p.verifier(),
        &chunk.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))?;
    let clocks = *clock.lock().unwrap_or_else(PoisonError::into_inner);
    emit(
        json!({"kind":"whir","log_rows":log_T,"snapshot_words_exponent":log_T+2,"commit_s":clocks[0].as_secs_f64(),"opening_s":clocks[1].as_secs_f64(),"proof_s":proof_s,"verified":true}),
    )
}
