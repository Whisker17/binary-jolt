//! Plans the device arena for the T26 shapes and times paired CPU and CUDA
//! proofs stage by stage.
//!
//! ```sh
//! # Arena plans with typed stages and the BitZ WHIR oracle. No GPU needed.
//! cargo run -p binary-jolt-cuda --example gpu_stage_audit --features test-utils --release -- --budget-only
//! # Include BitZ's native arithmetic and auxiliary reduction tables.
//! cargo run -p binary-jolt-cuda --example gpu_stage_audit --features cuda,test-utils --release -- --budget-only
//! # Paired CPU and GPU proofs, written to DIR/stage-timings.jsonl.
//! cargo run -p binary-jolt-cuda --example gpu_stage_audit --features cuda,test-utils --release -- \
//!     --out DIR [--max-log-t 26] [--filter rv64im/T26]
//! # Advised RV64IM streaming at T26, including per-chunk CUDA transfer checks.
//! cargo run -p binary-jolt-cuda --example gpu_stage_audit --features cuda,test-utils --release -- \
//!     --out DIR --filter continuations
//! # Audit real SHA-2, BTreeMap, dense M and Ethereum-geometry workloads.
//! cargo run -p binary-jolt-cuda --example gpu_stage_audit --features cuda,test-utils --release -- \
//!     --out DIR --real-workloads [--max-log-t 20]
//!
//! # CPU-only stage timings for a T26 counting loop.
//! cargo run -p binary-jolt-cuda --example gpu_stage_audit --features test-utils --release -- \
//!     --out DIR --cpu-only --filter rv64i/T26
//! ```
//! Set `BINARY_JOLT_CUDA_ROUTER_TIMINGS=1` for a diagnostic run with CUDA event
//! durations for the router cycles graph, round producers, and terminal producers.
//!
//! `--budget-only` plans folded `spartan.outer`, trace expansion, router
//! layouts, the memory batches with a 2^22-word image, and `reduce.cycles`
//! for RV64I, RV64IM and the mask-63 `scoped_eth_block` estimate at log T 18,
//! 20, 22, 24, 25 and 26. RV64IM plans for one MUL record per four cycles.
//! RV64IM and mask-63 reserve the reference family tail. A committed RV64IM
//! shape also plans the BitZ opening for one record per 64 cycles split across
//! MUL, MULH, DIV and REM. Both builds plan its arithmetic and reduction
//! tables. The audit prints a JSON object to stdout and a summary to stderr
//! for each shape. It requires each plan to admit the WHIR commit and fit
//! within [`DEVICE_BYTES`](binary_jolt_cuda::DEVICE_BYTES). It also caps the outer tables at 73 bytes per
//! cycle (4.56 GiB at log T 26).
//! The T26 Ethereum arena estimate retains the 2^25-word RAM and 2^22-word
//! image for stress testing. The timed RV64IM proof uses the benchmark
//! row with 2^20 RAM words and 2^18 image words.
//! The budget also includes the RV64IM continuation case. Use `--budget-only
//! --filter continuations` to plan only its arena.
//!
//! `--out` proves each case twice on the CPU and twice through a CUDA session
//! (cold, then warm), verifies every proof, and requires the GPU proof bytes to
//! equal the CPU's. It requires the ingress, commit, open, outer and image
//! overrides and resident outer inputs on all cases. For RV64I and occupied
//! RV64IM, the zero-fallback router gate requires one device batch, positive
//! launches and no CPU span for each router stage. These cases also require
//! device `reduce.cycles`. The audit compares planned and executed device
//! batches in `prove_total.stage_work`. The capability check refuses the
//! occupied mask-63 proof before device planning. These cases require two
//! verified CPU proofs, the exact configuration refusal and zero device work.
//! RV64I and RV64IM require all memory batches on the device, including
//! the hosted record check for `bitz_aux/rv64im/T16`.
//! Each paired native run lists CPU fallback spans and counter evidence
//! in its `prove_total.cpu_fallbacks` record. All RV64I and RV64IM cases
//! fail on unexpected evidence at every trace size. The final stderr
//! summary lists all fallback spans and memory fallback calls.
//! The mixed and single-record RV64IM cases require device work in
//! `memory.bytecode:RecordCheck`. Mixed RV64IM also requires device BitZ
//! arithmetic, reduction and opening. The mixed T26 case requires a second
//! auxiliary WHIR level on the device.
//! The audit reports warm RV64I T26 `cuda.memory.image` against the 3 ms target
//! and enforces a 10 ms interim ceiling. The top-level GPU spans must cover at
//! least 95% of each proof's wall time. The audit checks WHIR opening budgets,
//! scheduled challenge folds, and use of the retained codeword when the plan
//! keeps it. The legacy cases are the stall-padded RV64I counting
//! loop (log T 18 to 26), stall-padded mixed RV64IM (18, 20 and 26),
//! single-record RV64IM (18), and `Configuration::ALL_ON` with `Xbigint`
//! (mask 63 at 18, 20 and 22). The audit also runs a T16 RV64IM workload with
//! an occupied BitZ auxiliary root. It pads legacy guests with stalls to
//! `2^log_t` cycles. Filters containing `real_` or
//! `eth_geometry` select real workloads, measure trace expansion, and require
//! GPU expansion on every device proof. `--geometry-only` builds real-workload
//! witnesses and plans the full arena from the admitted opcode counts
//! without proving.
//! `--filter` keeps the cases whose label, such as
//! `mixed_rv64im/rv64im/T26`, `mixed_eth/mask63/T18`, or `bitz_aux/rv64im/T16`,
//! contains it. The example
//! writes each record to `DIR/stage-timings.jsonl` in the schema of
//! `gpu-timing-report.py`, reports each failed check on stderr, and exits 1 if
//! any check failed. Without feature `cuda`, or without a device, it still
//! writes the CPU records and fails the GPU checks. `--cpu-only` verifies CPU
//! proofs and records their timings without opening a device.
//! The opt-in continuation case proves two chunks, verifies their composition,
//! compares proof and certificate bytes, and caps D2H at 64 MiB per chunk.
//!
//! The span records come from a [`Layer`](tracing_subscriber::Layer) that times every `INFO`
//! span from its first entry to its last exit. Spans directly under the proof's root are
//! top-level; a lone child covering at least 95% of its parent is replaced by
//! its children, so the top-level spans partition the proof without overlap.
//! A span carrying `device_ms` uses the measured device duration instead.

use std::error::Error;
use std::fmt::Debug;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use binary_jolt_cuda::{device, prefer_eager_module_loading};

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "gpu_stage_audit only uses IntegerBridgeCapacity::new from bridge.rs"
    )
)]
#[path = "../../src/continuation_plan/bridge.rs"]
mod bridge;
mod budget;
mod continuations;
mod fixture;
mod preflight;
mod reducer;
mod runner;
mod shape;
mod stage_report;
#[cfg(test)]
mod tests;
mod timing;
mod workload;
mod workloads;

use budget::budget;
use runner::audit;

type Failure = Box<dyn Error>;

const MIB: f64 = (1_u64 << 20) as f64;
const GIB: f64 = (1_u64 << 30) as f64;

fn debug(error: impl Debug) -> Failure {
    format!("{error:?}").into()
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB
}

struct Options {
    budget_only: bool,
    out: Option<PathBuf>,
    max_log_t: u8,
    filter: Option<String>,
    real_workloads: bool,
    cpu_only: bool,
    geometry_only: bool,
    diagnostic: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            budget_only: false,
            out: None,
            max_log_t: 26,
            filter: None,
            real_workloads: false,
            cpu_only: false,
            geometry_only: false,
            diagnostic: false,
        }
    }
}

const USAGE: &str = "usage: gpu_stage_audit (--preflight BYTEGATE | \
     --budget-only | --out DIR [--max-log-t N] [--filter SUBSTR] \
     [--real-workloads] [--diagnostic] [--cpu-only | --geometry-only])";

fn options() -> Result<Options, Failure> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--budget-only" => options.budget_only = true,
            "--out" => options.out = Some(PathBuf::from(value()?)),
            "--max-log-t" => options.max_log_t = value()?.parse()?,
            "--filter" => options.filter = Some(value()?),
            "--real-workloads" => options.real_workloads = true,
            "--cpu-only" => options.cpu_only = true,
            "--geometry-only" => options.geometry_only = true,
            "--diagnostic" => options.diagnostic = true,
            _ => return Err(format!("unknown argument {arg}\n{USAGE}").into()),
        }
    }
    if std::env::var_os("BINARY_JOLT_CUDA_ROUTER_TIMINGS").is_some_and(|v| v == "1") {
        options.diagnostic = true;
    }
    if options.budget_only == options.out.is_some()
        || (options.cpu_only && options.geometry_only)
        || (options.budget_only && (options.cpu_only || options.geometry_only))
    {
        return Err(USAGE.into());
    }
    Ok(options)
}

fn main() -> Result<ExitCode, Failure> {
    // SAFETY: first statement of `main`; no threads exist and no CUDA call has run.
    let _ = unsafe { prefer_eager_module_loading() };
    if let [option, path] = std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        if option == "--preflight" {
            let gate = std::fs::read_to_string(path)?;
            let mut out = io::stdout().lock();
            preflight::visit(Some(&gate), |name, ingress, config, result| {
                writeln!(out, "{name} {ingress} {} {result:?}", config.mask())?;
                Ok(())
            })?;
            return Ok(ExitCode::SUCCESS);
        }
    }
    let options = options()?;
    let (failures, fallback_summary) = match &options.out {
        None => (budget(&mut io::stdout().lock(), &options)?, None),
        Some(out) => {
            let (failures, summary) = audit(out, &options)?;
            (failures, Some(summary))
        }
    };
    let mut stderr = io::stderr().lock();
    for failure in &failures {
        writeln!(stderr, "FAIL {failure}")?;
    }
    if let Some(summary) = fallback_summary {
        writeln!(stderr, "{summary}")?;
    }
    Ok(if failures.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
