//! Equal-work binary multiply comparisons using the round-1 component hooks.
//! Build separately; run one interleaved round per benchmark-lock acquisition.
//! The directory contains the `binperf-*` ELF guests. `--details` enables inclusive
//! component spans; leave it off for latency measurements. Every proof is verified.
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    reason = "manual benchmark fails immediately on invalid input or a failed proof"
)]

#[path = "binary_multiply_profile/arms.rs"]
mod arms;
#[expect(dead_code, reason = "the fixture uses a subset of the ISA encodings")]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[expect(dead_code, reason = "the benchmark uses compiled guests")]
#[path = "../tests/support/binary_multiply.rs"]
mod fixture;
#[path = "../benches/support/real/components.rs"]
mod real_components;
#[expect(dead_code, unused_imports, reason = "only driver timing is needed")]
#[path = "../benches/support/real/profile.rs"]
mod real_profile;
#[cfg(test)]
#[path = "../tests/support/segment_replay.rs"]
mod segment_replay;
#[cfg(test)]
#[expect(dead_code, reason = "the shared timing test uses the narrow fixture")]
#[path = "../benches/support/witness.rs"]
mod witness;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::{
    backend::BinaryJoltBackend, commitment::transparent::TransparentBits, prover::prove,
};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::Admission,
    program::ProgramMode,
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use rayon::ThreadPoolBuilder;
use real_components::ComponentTiming;
use real_profile::Driver;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, error::Error, fmt::Write as _, path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let directory = PathBuf::from(args.next().expect("guest ELF directory"));
    let workload = args.next().expect("carryless, horner, inner or mixed");
    let count: u64 = args.next().expect("iteration count").parse()?;
    if workload == "compatibility" {
        return compatibility();
    }
    let mut density = "dense";
    let mut details = false;
    let mut prepare_only = false;
    let mut reverse = false;
    let mut mode = ProgramMode::Committed;
    let mut samples = 1;
    let mut only = None;
    let mut control_log_t = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--realistic" => density = "realistic",
            "--details" => details = true,
            "--prepare-only" => prepare_only = true,
            "--reverse" => reverse = true,
            "--public" => mode = ProgramMode::Public,
            "--samples" => samples = args.next().expect("samples").parse()?,
            "--control-log-t" => {
                control_log_t = Some(args.next().expect("control log T").parse::<u8>()?);
            }
            "--arm" => only = Some(args.next().expect("arm")),
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    if count >= 1 << 63 || control_log_t.is_some_and(|t| t >= usize::BITS as u8) || samples == 0 {
        return Err(
            "iteration count or trace exponent exceeds host bounds, or samples is zero".into(),
        );
    }
    let mut arms: Vec<_> = arms::all().filter(|(name, ..)| *name == workload).collect();
    if arms.is_empty() {
        return Err("unknown workload".into());
    }
    if reverse {
        arms.reverse();
    }
    if let Some(only) = only {
        arms.retain(|(_, arm, _, _)| *arm == only);
        if arms.is_empty() {
            return Err("unknown arm".into());
        }
    }
    let components = details.then(ComponentTiming::install).transpose()?;
    let pool = ThreadPoolBuilder::new().num_threads(12).build()?;
    let mut outputs = BTreeMap::new();
    for sample in 0..samples {
        for &(_, arm, ref name, configuration) in &arms {
            if let Some(components) = &components {
                components.clear();
            }
            let path = directory.join(name);
            let elf = std::fs::read(if path.is_file() {
                path
            } else {
                path.with_extension("elf")
            })?;
            let input = count | (u64::from(density == "realistic") << 63);
            let setup_started = Instant::now();
            let prepared = pool.install(|| {
                fixture::prepare_elf_padded_with_scheme::<WhirBits>(
                    &elf,
                    configuration,
                    mode,
                    &input.to_le_bytes(),
                    (),
                    if arm.ends_with("control") {
                        control_log_t
                    } else {
                        None
                    },
                    &Admission::fixture::<WhirBits>(configuration, mode),
                )
            });
            let setup_s = setup_started.elapsed().as_secs_f64();
            let output = prepared.statement.device.outputs.clone();
            if matches!(arm, "native" | "software") {
                for previous in outputs.values() {
                    assert_eq!(previous, &output, "equal-work outputs differ");
                }
                let _ = outputs.insert(arm, output.clone());
            }
            let mut phases = BTreeMap::new();
            let mut digest = None;
            let mut proof_bytes = None;
            let mut prove_s = None;
            if !prepare_only {
                let (elapsed, result) = pool.install(|| {
                    let driver = Driver::new();
                    let start = Instant::now();
                    let result = driver.prove::<WhirBits>(
                        &prepared.preprocessing,
                        &prepared.statement,
                        &prepared.witness,
                    );
                    let elapsed = start.elapsed();
                    let result = result.map(|(proof, mut walls)| {
                        driver.record_phases(&mut walls, details);
                        (proof, walls)
                    });
                    (elapsed, result)
                });
                let (proof, walls) = result?;
                prove_s = Some(elapsed.as_secs_f64());
                phases.extend(walls);
                let bytes = &proof;
                digest = Some(proof_digest(bytes));
                proof_bytes = Some(bytes.len());
                verify(VerifyRequest::bytes(
                    prepared.preprocessing.verifier(),
                    &prepared.statement,
                    &proof,
                    ByteAdmission::Execution,
                    Single::default(),
                ))?;
            }
            let spans = components.as_ref().map(ComponentTiming::take);
            println!(
                "{}",
                json!({
                    "workload": workload, "density": density, "iterations": count, "work_iterations": count,
                    "binary_records": if arm == "native" { count * match workload.as_str() { "carryless" => 6, "mixed" => 8, _ => 1 } } else { 0 },
                    "arm": arm, "sample": sample, "threads": 12,
                    "mode": format!("{mode:?}"), "configuration": configuration.to_string(),
                    "log_T": prepared.witness.trace_exponent().unwrap().get(), "padded_cycles": prepared.witness.cycle_count(),
                    "log_K_bytecode": prepared.witness.layout().log_K_bytecode(),
                    "log_K_ram": prepared.witness.layout().log_K_ram(),
                    "output": output, "setup_s": setup_s, "prove_s": prove_s,
                    "proof_sha256": digest, "proof_bytes": proof_bytes,
                    "phases_s": phases.into_iter().map(|(k,v)| (k,v.as_secs_f64())).collect::<BTreeMap<_,_>>(),
                    "spans_s": spans.map(|s| s.into_iter().map(|(k,v)| (k,(v.elapsed.as_secs_f64(),v.count))).collect::<BTreeMap<_,_>>()),
                })
            );
        }
    }
    Ok(())
}

fn compatibility() -> Result<(), Box<dyn Error>> {
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    let backend = BinaryJoltBackend::optimized();
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        for configuration in fixture::configurations().chain([
            Configuration::RV64I,
            Configuration::RV64I.with(Addon::Zicclsm),
            Configuration::RV64I.with(Addon::M),
        ]) {
            for empty in [false, true] {
                if empty && (configuration.zbc() || configuration.xgf128() || !configuration.m()) {
                    continue;
                }
                let elf = build_elf64(
                    &fixture::guest_words(if empty {
                        Configuration::RV64I
                    } else {
                        configuration
                    }),
                    &[],
                    StrtabOrder::GnuLd,
                );
                let prepared = fixture::prepare_elf(&elf, configuration, mode, &[]);
                let proof = prove::<TransparentBits>(
                    &prepared.preprocessing,
                    &prepared.statement,
                    &prepared.witness,
                    &backend,
                )?;
                verify(VerifyRequest::bytes(
                    prepared.preprocessing.verifier(),
                    &prepared.statement,
                    &proof,
                    ByteAdmission::Execution,
                    Single::default(),
                ))?;
                let bytes = &proof;
                println!(
                    "{}",
                    json!({
                        "configuration": configuration.to_string(), "mode": format!("{mode:?}"),
                        "empty": empty, "proof_bytes": bytes.len(),
                        "proof_sha256": proof_digest(bytes),
                    })
                );
            }
        }
    }
    Ok(())
}

fn proof_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}
