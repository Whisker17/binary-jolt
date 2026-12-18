//! Committed RV64IM recursion fixture using the compiled modular multiplication guest.
use crate::{
    corpus::cases::{frame, Context},
    outer::{rv64im_row, verify_pinned, OUTER_SUCCESS, RV64IM_CONFIGURATION},
    provenance::sha256,
    real_programs,
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    prover::{prove, wire_log},
};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{descriptor::RegistrationDescriptor, Admission},
    program::ProgramMode,
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use common::jolt_device::MemoryConfig;
use rayon::ThreadPoolBuilder;
use serde_json::json;
use std::{error::Error, fs, io::Error as IoError, path::Path, time::Instant};

const ELF: &[u8] = include_bytes!("../../benches/guests/mext/modmul256/guest-m.elf");
const SEED: u64 = 0xd1b5_4a32_d192_ed03;
const MIN_LOG_T: u8 = 20;

fn iterations(log_t: u8, trace_bits: u64) -> Result<u64, &'static str> {
    let trace_size = 1_u64.checked_shl(u32::from(log_t)).unwrap_or(0);
    if log_t < MIN_LOG_T || trace_bits & trace_size == 0 {
        return Err("log T is outside the calibrated RV64IM benchmark range");
    }
    // Use the log T 24 calibration (46,000 iterations) and round up to
    // preserve the log T 20 request's 3,000 iterations.
    let scaled = 2_875 * (trace_size >> MIN_LOG_T);
    Ok(scaled.next_multiple_of(1_000))
}

pub(super) fn generate(directory: &Path, log_t: u8) -> Result<(), Box<dyn Error>> {
    let row = rv64im_row()?;
    let iterations = iterations(log_t, row.fields().sizes.trace_bits)?;
    generate_workload(directory, row, iterations, Some(log_t))
}

pub(super) fn generate_smoke(directory: &Path) -> Result<(), Box<dyn Error>> {
    generate_workload(directory, rv64im_row()?, 1, None)
}

fn generate_workload(
    directory: &Path,
    row: RegistrationDescriptor,
    iterations: u64,
    expected_log_t: Option<u8>,
) -> Result<(), Box<dyn Error>> {
    let input = [iterations.to_le_bytes(), SEED.to_le_bytes()].concat();
    let memory = MemoryConfig {
        max_input_size: 16,
        max_output_size: 32,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: 4096,
        program_size: None,
    };
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let pool = ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.install(|| -> Result<(), Box<dyn Error + Send + Sync>> {
        let p = real_programs::prepare_with::<WhirBits>(
            ELF,
            memory,
            DecodeMode::Strict,
            RV64IM_CONFIGURATION,
            &input,
            ProgramMode::Committed,
            (),
            None,
            &admission,
        )?;
        let log_t = p.witness.trace_exponent()?.get();
        if p.statement.device.panic || expected_log_t.is_some_and(|expected| log_t != expected) {
            return Err(format!(
                "compiled RV64IM workload produced log T {log_t} from {} rows (panic: {}), requested {expected_log_t:?}",
                p.cycles, p.statement.device.panic,
            )
            .into());
        }
        let proving = Instant::now();
        let (proof, logs) = wire_log::capture(|| prove(
            &p.preprocessing,
            &p.statement,
            &p.witness,
            &BinaryJoltBackend::optimized(),
        ));
        let bytes = proof?;
        let prove_seconds = proving.elapsed().as_secs_f64();
        let verifier = p.preprocessing.verifier();
        verify(VerifyRequest::bytes(verifier, &p.statement, &bytes, ByteAdmission::Execution, Single::default()))?;
        let header = inspect(&bytes, verifier, &p.statement)?;
        let key = verifier
            .key()
            .ok_or("compiled RV64IM workload has no committed key")?
            .to_bytes();
        let counts = &header.counts().ok_or("proof has no M records")?.integer_counts;
        let context = Context::new(RV64IM_CONFIGURATION, &p.statement, &key).bytes;
        let request = frame(&context, &bytes);
        let receipt = verify_pinned(&request, &context);
        if receipt != Ok(OUTER_SUCCESS) {
            return Err(format!("encoded RV64IM request returned {receipt:?}").into());
        }
        fs::create_dir_all(directory)?;
        fs::write(directory.join("context.bin"), &context)?;
        fs::write(directory.join("accepted.bin"), &request)?;
        println!(
            "{}",
            json!({
                "configuration": "RV64IM", "digest": "SHA3-256", "log_T": log_t,
                "descriptor_digest": row.digest().0,
                "column_continuation": logs.iter().flatten().any(|item|item.label=="open.columns"),
                "cycles": p.cycles, "iterations": iterations, "elf_sha256": sha256(ELF),
                "proof_bytes": bytes.len(), "proof_sha256": sha256(&bytes),
                "request_sha256": sha256(&request), "context_sha256": sha256(&context),
                "integer_counts": counts, "m_records": counts.iter().sum::<u64>(),
                "prove_seconds": prove_seconds,
            })
        );
        Ok(())
    })
    .map_err(|error| IoError::other(error).into())
}

#[cfg(test)]
mod tests {
    use super::{iterations, rv64im_row};
    use std::error::Error;

    #[test]
    fn scales_within_benchmark_trace_domain() -> Result<(), Box<dyn Error>> {
        let trace_bits = rv64im_row()?.fields().sizes.trace_bits;
        for (log_t, count) in [(20, 3_000), (24, 46_000), (25, 92_000), (26, 184_000)] {
            assert_eq!(iterations(log_t, trace_bits), Ok(count));
        }
        for log_t in [19, 27, 64] {
            assert!(iterations(log_t, trace_bits).is_err());
        }
        Ok(())
    }
}
