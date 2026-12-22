//! One process shares the prover integration fixtures and the offline planner.
use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use binary_jolt_planner::{
    catalogue::{run, write_changed, Mode, Options, Stage, REGISTRY, TOOLING_FEATURES},
    family_levels, sweeps,
};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::{admission::descriptor::rows, public::routes::lane_route_bytes};
use rayon::prelude::*;

use super::{
    bitz::staged::{continuations::budgeted, determinism},
    grind_audit::{self, routes},
};

#[expect(
    dead_code,
    clippy::unwrap_used,
    reason = "the staged ELF inventory replaces the golden test's Git query"
)]
#[path = "../../../binary-jolt-isa/tests/support/decode.rs"]
mod decode;
#[path = "../../examples/generate_digest_fixture.rs"]
mod digest;
#[path = "../support/shape_inputs.rs"]
mod shape_inputs;

// keep: (d) the CPU stage regenerates the selected protocol fixtures with their original checks
#[test]
#[ignore = "python3 -B scripts/binary_jolt_regen.py --write cpu"]
fn cpu() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env::var("REGEN_ROOT")?);
    let output = PathBuf::from(env::var("REGEN_OUT")?);
    let tasks = env::var("REGEN_CPU_TASKS")?;
    let mut embedded_changed = false;
    for task in tasks.lines() {
        let start = Instant::now();
        match task {
            "mul" => {
                let path = output
                    .join("crates/binary-jolt-prover/tests/rest/advice/generated_mul_schedule.rs");
                let _ = write_changed(&path, rows::mul_schedule_source()?.as_bytes())?;
            }
            "registration" => {
                let path = output.join("scripts/fixtures/registration_descriptor.json");
                let _ = write_changed(&path, rows::registration_vectors()?.as_bytes())?;
            }
            "continuations" => {
                budgeted::generate_budgeted_integer_continuation_vectors();
                determinism::generate_late_integer_sha3_proof_vectors();
            }
            "digest" => digest::generate(PathBuf::from("tests/vectors"), false)?,
            "routes" => {
                embedded_changed |= write_changed(
                    root.join("crates/binary-jolt-verifier/src/public/routes/lane_routes.bin"),
                    lane_route_bytes(),
                )?;
            }
            "shapes" => embedded_changed |= shape_inputs::export()?,
            "decode" => {
                let inventory = env::var("BINARY_JOLT_DECODE_ELF_PATHS")?;
                let paths: Vec<_> = inventory.lines().collect();
                let text: String = paths
                    .into_par_iter()
                    .map(|path| decode::digest(&root, path))
                    .collect();
                let _ = write_changed(
                    root.join("crates/binary-jolt-isa/tests/fixtures/decode_digests.txt"),
                    text.as_bytes(),
                )?;
            }
            "family" => {
                let replays = PathBuf::from(env::var("BINARY_JOLT_FAMILY_REPLAY_DIR")?);
                fs::create_dir_all(&replays)?;
                grind_audit::every_route_phase_meets_the_loss_rule_or_is_listed();
                grind_audit::public_m_and_bigint_replay();
                routes::route_7_zicclsm();
                routes::route_8_rv64im();
                routes::exempt_m_round_trip();
                routes::route_9_continuation();
                routes::route_10_multi_family();
                routes::continuation_middle_replay();
                routes::public_zbc_replay();
                writeln!(
                    std::io::stderr(),
                    "family replays: {:.3}s",
                    start.elapsed().as_secs_f64()
                )?;
                family_levels::publish(
                    Mode::Write,
                    &replays,
                    &output.join("crates/binary-jolt-planner/data/family-level-inputs.json"),
                    Some(&output.join("crates/binary-jolt-verifier/src/admission/descriptor/soundness_generated.rs")),
                )?;
            }
            "bitz" if tasks.lines().any(|name| name == "catalogue") => continue,
            "bitz" | "transcript" => sweeps::publish(&root, task, "--write")?,
            // The verifier embeds both the route template and block inputs.
            "catalogue" if embedded_changed => {
                let status = Command::new("bash")
                    .args(["-c", &env::var("REGEN_CATALOGUE")?])
                    .current_dir(&root)
                    .status()?;
                if !status.success() {
                    return Err(format!("rebuilt catalogue exited with {status}").into());
                }
            }
            "catalogue" => {
                let report = run(&Options {
                    registry: root.join(REGISTRY),
                    root: root.clone(),
                    stage: Some(Stage::Catalogue),
                    mode: Mode::Write,
                });
                if !report.complete() {
                    return Err(report.to_json(&TOOLING_FEATURES).to_string().into());
                }
            }
            _ => return Err(format!("unknown CPU recipe {task}").into()),
        }
        use std::io::Write;
        writeln!(
            std::io::stderr(),
            "{task}: {:.3}s",
            start.elapsed().as_secs_f64()
        )?;
    }
    Ok(())
}
