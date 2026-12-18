//! Generates, certifies and reports binary-jolt's Johnson-regime WHIR schedules.

use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use binary_jolt_planner::{
    check, compose_report, families_report, generate, jobs, johnson_committed_table,
    johnson_tables_from, join_report, manifest_text, openings, parameter_sets, parse_manifest,
    table, trace_parameter_sets, Table, JOHNSON_COMMAND,
};
use clap::Parser;
use rayon::ThreadPoolBuilder;

const MANIFEST: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../scripts/binary_jolt_johnson_schedules.json"
);

const WHIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../binary-jolt-verifier/src/whir"
);

/// Search, certify and report the Johnson-regime schedule manifest.
#[derive(Parser)]
#[command(arg_required_else_help = true)]
struct Args {
    /// Search every row and write the manifest.
    #[arg(long)]
    generate: bool,
    /// Rebuild every row from its recorded decisions, verify every bound exactly, search
    /// every row again and require the manifest's exact text, and compare the verifier's
    /// Johnson tables with the certified manifest.
    #[arg(long)]
    check: bool,
    /// Write the verifier's Johnson trace, static, snapshot and committed tables from the
    /// certified manifest.
    #[arg(long)]
    write_johnson: bool,
    /// The directory of the Johnson tables.
    #[arg(long, default_value = WHIR)]
    whir: PathBuf,
    /// Print the size tables.
    #[arg(long)]
    table: bool,
    /// Certify the committed-mode slice joins, compare `committed_johnson.rs`, and print the report.
    #[arg(long)]
    join: bool,
    /// Print the composed soundness bounds.
    #[arg(long)]
    compose: bool,
    /// Certify and print the family opening envelope and backend resources.
    #[arg(long)]
    families: bool,
    /// Worker threads (default: all cores).
    #[arg(long)]
    workers: Option<usize>,
    /// The manifest path.
    #[arg(long, default_value = MANIFEST)]
    manifest: PathBuf,
}

fn verify_table(whir: &Path, table: &Table) -> Result<(), Box<dyn Error>> {
    let path = whir.join(table.file);
    let current = fs::read_to_string(&path).map_err(|err| format!("{}: {err}", path.display()))?;
    if current != table.text {
        return Err(format!("{} is stale; run `{JOHNSON_COMMAND}`", path.display()).into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if let Some(workers) = args.workers {
        ThreadPoolBuilder::new()
            .num_threads(workers)
            .build_global()?;
    }
    let mut out = io::stdout().lock();
    if args.generate {
        let start = Instant::now();
        let total = jobs().len();
        let done = AtomicUsize::new(0);
        let rows = generate(|id| {
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            let _ = writeln!(io::stderr(), "{n}/{total} {id}");
        })?;
        fs::write(&args.manifest, manifest_text(&rows))?;
        writeln!(
            out,
            "{} in {:.1} s",
            args.manifest.display(),
            start.elapsed().as_secs_f64()
        )?;
    }
    let text = fs::read_to_string(&args.manifest)?;
    if args.check && !args.generate && manifest_text(&generate(|_| {})?) != text {
        return Err(format!(
            "{} differs from the planner's search; run `--generate`",
            args.manifest.display()
        )
        .into());
    }
    let manifest = parse_manifest(&text, &parameter_sets())?;
    let sets = trace_parameter_sets();
    let certified = check(&manifest)?;
    if args.check {
        writeln!(
            out,
            "The search reproduces the manifest. Certified {} trace, {} static and {} snapshot \
             Johnson schedules and {} auxiliary-set trace \
             schedules and {} speculative auxiliary pricing rows; every phase error <= 2^-128 and every Theorem 4.10 hypothesis holds.",
            certified.traces().len(),
            certified.statics().len(),
            certified.snapshots().len(),
            certified.auxiliary().len(),
            certified.auxiliary_pricing().len()
        )?;
        let milli = certified.public_kappa_milli();
        writeln!(
            out,
            "Every public trace row composes to kappa_avg >= {}.{:03} (v = 2^21).",
            milli / 1000,
            milli % 1000
        )?;
        writeln!(
            out,
            "Certificate proves feasibility, not global byte optimality or Rust conformance."
        )?;
    }
    let selected_openings = if args.check || args.write_johnson || args.join || args.compose {
        Some(openings(&certified, &sets)?)
    } else if args.families {
        Some(openings(&certified, &sets[..1])?)
    } else {
        None
    };
    if let Some(openings) = &selected_openings {
        if args.check || args.write_johnson {
            for table in johnson_tables_from(openings)? {
                if args.write_johnson {
                    let path = args.whir.join(table.file);
                    fs::write(&path, table.text)?;
                    writeln!(out, "{}", path.display())?;
                } else {
                    verify_table(&args.whir, &table)?;
                }
            }
            if !args.write_johnson {
                writeln!(out, "The four Johnson tables match the certified manifest.")?;
            }
        }
    }
    if args.table {
        write!(out, "{}", table(&certified, &sets))?;
    }
    if let Some(openings) = &selected_openings {
        if args.join {
            if !(args.check || args.write_johnson) {
                verify_table(&args.whir, &johnson_committed_table(openings)?)?;
            }
            write!(out, "{}", join_report(openings))?;
        }
        if args.compose {
            write!(out, "{}", compose_report(openings)?)?;
        }
        if args.families {
            write!(out, "{}", families_report(openings)?)?;
        }
    }
    Ok(())
}
