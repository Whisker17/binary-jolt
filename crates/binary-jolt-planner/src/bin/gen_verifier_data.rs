//! Checks or regenerates the verifier data of every registered program, stage by stage.
//!
//! Prints one JSON result per entry and check to standard output, and the summary line to
//! standard error. Exits nonzero when a check fails or the requested stage needs a check
//! that is not implemented yet. Omitting `--stage` requests the full workflow.

use std::error::Error;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use binary_jolt_planner::catalogue::{run, Mode, Options, Stage, REGISTRY, TOOLING_FEATURES};
use clap::Parser;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

#[derive(Parser)]
struct Args {
    /// The application registry (default: `crates/binary-jolt-planner/data/binary-jolt-programs.json`).
    #[arg(long)]
    registry: Option<PathBuf>,
    /// The last stage to require: catalogue, manifests, routes, structure, decode or images.
    #[arg(long, value_parser = Stage::from_str)]
    stage: Option<Stage>,
    /// Recompute every asset and the manifest and compare them without writing.
    #[arg(long, conflicts_with = "write", required_unless_present = "write")]
    check: bool,
    /// Regenerate assets through their owners and write the manifest. Certificate checks
    /// stay read-only, and a stale lane route template fails with its writer's command,
    /// because this binary embeds the template it was built with.
    #[arg(long)]
    write: bool,
}

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let args = Args::parse();
    let root = PathBuf::from(ROOT).canonicalize()?;
    let registry = match args.registry {
        Some(path) => std::env::current_dir()?.join(path),
        None => root.join(REGISTRY),
    };
    let report = run(&Options {
        registry: registry.canonicalize().unwrap_or(registry),
        root,
        stage: args.stage,
        mode: if args.write { Mode::Write } else { Mode::Check },
    });
    let text = serde_json::to_string_pretty(&report.to_json(&TOOLING_FEATURES))?;
    writeln!(io::stdout().lock(), "{text}")?;
    writeln!(io::stderr().lock(), "{}", report.summary())?;
    Ok(if report.complete() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
