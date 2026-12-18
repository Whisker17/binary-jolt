use std::{
    env::consts::{ARCH, OS},
    ffi::{OsStr, OsString},
    io::{self, BufWriter, Write},
    num::NonZeroUsize,
    os::unix::process::ExitStatusExt,
    path::Path,
    process::Command,
    time::Instant,
};

use serde::{Deserialize, Serialize};

use super::{
    host::{Host, Load},
    prove::{AdmissionTier, Measurement, Metrics, TIMER_DEFINITIONS},
    workload::Workload,
    BenchResult,
};

#[derive(Deserialize, Serialize, PartialEq)]
struct Build {
    profile: String,
    features: Vec<String>,
    rustc: String,
    rustflags: Vec<String>,
    architecture: String,
    timer_definitions: String,
}

#[derive(Deserialize, Serialize)]
pub(super) struct ChildReport<M> {
    build: Build,
    measured: Option<M>,
}

impl<'a> ChildReport<&'a Measurement> {
    pub(super) fn new(measured: Option<&'a Measurement>, phases: bool) -> Self {
        let strings = |value: &str, separator| {
            value
                .split(separator)
                .filter(|field| !field.is_empty())
                .map(str::to_owned)
                .collect()
        };
        Self {
            build: Build {
                profile: env!("BENCH_PROFILE").to_owned(),
                features: strings(env!("BENCH_FEATURES"), ','),
                rustc: env!("BENCH_RUSTC").to_owned(),
                rustflags: strings(env!("BENCH_RUSTFLAGS"), '\x1f'),
                architecture: ARCH.to_owned(),
                timer_definitions: format!("{TIMER_DEFINITIONS}. Chrome spans enabled: {phases}"),
            },
            measured,
        }
    }
}

#[derive(Serialize, PartialEq)]
struct ComparisonIdentity<'a> {
    cpu: &'a str,
    rustc: String,
    rustflags: Vec<String>,
    guest_elf_sha256: String,
    guest_input_sha256: String,
    admission: AdmissionTier,
    timer_definitions: String,
}

#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Arm {
    Base,
    Head,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Head => "head",
        }
    }
}

#[derive(Serialize)]
struct Pair<'a> {
    base: &'a str,
    head: &'a str,
    host: &'a str,
}

#[derive(Serialize)]
pub(super) struct Results<'a> {
    schema_version: u8,
    commit: &'a str,
    #[serde(flatten)]
    pair: Option<Pair<'a>>,
    samples: Vec<Sample<'a>>,
    continuations: [(); 0],
    inventory: [(); 0],
    #[serde(skip)]
    host: &'a Host,
}

pub(super) struct SampleRequest<'a, 'run> {
    pub workload: Workload,
    pub threads: NonZeroUsize,
    pub exe: &'run Path,
    pub commit: &'a str,
    pub sample_index: usize,
    pub arm: Arm,
    pub pair_position: usize,
    pub phases: Option<&'run Path>,
}

#[derive(Serialize)]
struct Sample<'a> {
    commit: &'a str,
    machine: &'a str,
    architecture: String,
    build_profile: String,
    features: Vec<String>,
    rayon_threads: usize,
    profile: String,
    requested_log_t: u8,
    #[serde(rename = "sample_index")]
    index: usize,
    argv: Vec<String>,
    timed_argv: Vec<String>,
    load_before: Load,
    load_after: Load,
    process_wall_ns: u128,
    peak_rss_bytes: Option<u64>,
    exit_code: i32,
    metrics: Option<Metrics>,
    diagnostic: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    comparison_identity: Option<ComparisonIdentity<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arm: Option<Arm>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pair_position: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    order: Option<usize>,
}

impl<'a> Results<'a> {
    pub(super) fn new(head: &'a str, base: Option<&'a str>, host: &'a Host) -> Self {
        Self {
            schema_version: 1,
            commit: head,
            pair: base.map(|base| Pair {
                base,
                head,
                host: &host.name,
            }),
            samples: Vec::new(),
            continuations: [],
            inventory: [],
            host,
        }
    }

    pub(super) fn next_order(&self) -> usize {
        self.samples.len() + 1
    }

    pub(super) fn sample(&mut self, request: SampleRequest<'a, '_>) -> BenchResult<()> {
        let SampleRequest {
            workload,
            threads,
            exe,
            commit,
            sample_index,
            arm,
            pair_position,
            phases,
        } = request;
        let profile = workload.profile.to_string();
        let requested_log_t = workload.exponent.get();
        let mut child = vec![
            exe.as_os_str().to_owned(),
            "--sample-child".into(),
            "--profile".into(),
            OsString::from(&profile),
            "--log-t".into(),
            requested_log_t.to_string().into(),
            "--threads".into(),
            threads.to_string().into(),
        ];
        if let Some(path) = phases {
            child.extend([OsString::from("--phases"), path.as_os_str().to_owned()]);
        }
        let mac = OS == "macos";
        let time_args = if mac {
            &["-l"][..]
        } else {
            &["-f", "bench_peak_rss_kib=%M", "--"]
        };
        let time = "/usr/bin/time";
        let mut command = Command::new(time);
        let _ = command.args(time_args).args(&child).env("LC_ALL", "C");
        let timed_argv = [OsStr::new(time)]
            .into_iter()
            .chain(command.get_args())
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();

        let load_before = Host::load()?;
        let started = Instant::now();
        let output = command.output();
        let process_wall_ns = started.elapsed().as_nanos();
        let (load_after, load_error) = match Host::load() {
            Ok(load) => (load, None),
            Err(error) => (
                load_before.clone(),
                Some(format!(
                    "load after sample unavailable, last observation shown: {error}"
                )),
            ),
        };
        let (mut exit_code, peak_rss_bytes, report, mut diagnostic) = match output {
            Ok(output) => {
                let status = output.status;
                let code = status
                    .code()
                    .unwrap_or_else(|| status.signal().map_or(1, |signal| 128 + signal));
                let stderr = String::from_utf8_lossy(&output.stderr);
                let (rss, stderr) = time_output(&stderr, mac);
                let report = serde_json::from_slice::<ChildReport<Measurement>>(&output.stdout);
                let diagnostic = if code == 0 {
                    report
                        .as_ref()
                        .err()
                        .map(|error| format!("invalid child report: {error}"))
                } else {
                    Some(format!("sample child exited with {code}: {stderr}"))
                };
                (code, rss, report.ok(), diagnostic)
            }
            Err(error) => (
                127,
                None,
                None,
                Some(format!("could not start sample: {error}")),
            ),
        };

        if let Some(error) = load_error {
            if exit_code == 0 {
                exit_code = 1;
            }
            diagnostic =
                Some(diagnostic.map_or_else(|| error.clone(), |other| format!("{other}\n{error}")));
        }
        let (build_profile, features, architecture, comparison_identity, metrics) = match report {
            Some(ChildReport { build, measured }) => {
                let (comparison_identity, metrics) = if let Some(measurement) =
                    measured.filter(|measured| {
                        measured.metrics.verified && exit_code == 0 && peak_rss_bytes.is_some()
                    }) {
                    (
                        Some(ComparisonIdentity {
                            cpu: &self.host.cpu,
                            rustc: build.rustc,
                            rustflags: build.rustflags,
                            guest_elf_sha256: measurement.guest_elf_sha256,
                            guest_input_sha256: measurement.guest_input_sha256,
                            admission: measurement.admission,
                            timer_definitions: build.timer_definitions,
                        }),
                        Some(measurement.metrics),
                    )
                } else {
                    (None, None)
                };
                (
                    build.profile,
                    build.features,
                    build.architecture,
                    comparison_identity,
                    metrics,
                )
            }
            None => (
                "unknown".to_owned(),
                Vec::new(),
                ARCH.to_owned(),
                None,
                None,
            ),
        };
        if exit_code == 0 && metrics.is_none() {
            exit_code = 1;
            let _ = diagnostic.get_or_insert_with(|| {
                "sample did not report verified metrics and peak RSS".to_owned()
            });
        }
        self.samples.push(Sample {
            commit,
            machine: &self.host.name,
            architecture,
            build_profile,
            features,
            rayon_threads: threads.get(),
            profile,
            requested_log_t,
            index: sample_index,
            argv: child
                .iter()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect(),
            timed_argv,
            load_before,
            load_after,
            process_wall_ns,
            peak_rss_bytes,
            exit_code,
            metrics,
            diagnostic,
            comparison_identity,
            arm: self.pair.as_ref().map(|_| arm),
            pair_position: self.pair.as_ref().map(|_| pair_position),
            order: self.pair.as_ref().map(|_| self.next_order()),
        });
        Ok(())
    }

    pub(super) fn summarize(&self, samples_per_arm: NonZeroUsize) -> BenchResult<()> {
        let stdout = io::stdout().lock();
        let mut stdout = BufWriter::new(stdout);
        let mut failures = 0;
        for sample in &self.samples {
            if let Some(diagnostic) = &sample.diagnostic {
                failures += 1;
                writeln!(
                    stdout,
                    "{} T{} {} sample {}: {diagnostic}",
                    sample.profile,
                    sample.requested_log_t,
                    sample.arm.map_or("", Arm::name),
                    sample.index
                )?;
            }
        }

        for arm in [Some(Arm::Base), Some(Arm::Head), None] {
            let group = self
                .samples
                .iter()
                .filter(|sample| sample.arm == arm)
                .filter_map(|sample| {
                    Some((
                        sample,
                        sample.metrics.as_ref()?,
                        sample.comparison_identity.as_ref()?,
                    ))
                });
            let Some((first, metrics, identity)) = group.clone().next() else {
                continue;
            };
            let mut measurements = [const { Vec::new() }; 9];
            for (sample, metrics, _) in group {
                for (values, value) in measurements.iter_mut().zip([
                    metrics.preprocess_ns,
                    metrics.trace_adapt_ns,
                    metrics.witness_ns,
                    metrics.prove_ns,
                    metrics.decode_ns,
                    metrics.verify_ns,
                    sample.process_wall_ns,
                    u128::from(
                        sample
                            .peak_rss_bytes
                            .ok_or("verified sample lacks peak RSS")?,
                    ),
                    metrics.proof_bytes as u128,
                ]) {
                    values.push(value as f64);
                }
            }
            writeln!(
                stdout,
                "{} T{} {} {} threads, {} verified samples",
                first.profile,
                first.requested_log_t,
                arm.map_or("", Arm::name),
                first.rayon_threads,
                measurements.first().map_or(0, Vec::len)
            )?;
            writeln!(
                stdout,
                "  host={} cpu={} arch={} commit={} build={} features={:?} rustc={} rustflags={:?}",
                first.machine,
                identity.cpu,
                first.architecture,
                first.commit,
                first.build_profile,
                first.features,
                identity.rustc,
                identity.rustflags,
            )?;
            writeln!(
                stdout,
                "  guest={} elf_sha256={} input_sha256={} configuration={} mode={} admission={:?} descriptor={}",
                metrics.guest, identity.guest_elf_sha256, identity.guest_input_sha256,
                metrics.configuration, metrics.program_mode, identity.admission,
                metrics.descriptor.as_deref().unwrap_or("none"),
            )?;
            for ((label, unit, scale, precision), values) in [
                ("preprocess", "ms", 1e6, 3),
                ("trace_adapt", "ms", 1e6, 3),
                ("witness", "ms", 1e6, 3),
                ("prove", "ms", 1e6, 3),
                ("decode", "ms", 1e6, 3),
                ("verify", "ms", 1e6, 3),
                ("process wall", "ms", 1e6, 3),
                ("peak_rss_bytes", "bytes", 1., 1),
                ("proof_bytes", "bytes", 1., 1),
            ]
            .into_iter()
            .zip(measurements)
            {
                if let Some([median, min, max]) =
                    spread(values).map(|stats| stats.map(|v| v / scale))
                {
                    writeln!(
                        stdout,
                        "  {label:<14} {median:>10.precision$} {unit} median ({min:.precision$}–{max:.precision$} {unit})"
                    )?;
                }
            }
        }
        if self.pair.is_some() {
            let mut base_first = 0;
            let ratios: Vec<_> = self
                .samples
                .as_chunks::<2>()
                .0
                .iter()
                .filter_map(|[first, second]| {
                    let ratio = first.paired_prove_ratio(second)?;
                    base_first += usize::from(first.arm == Some(Arm::Base));
                    Some(ratio)
                })
                .collect();
            if !samples_per_arm.get().is_multiple_of(2) {
                writeln!(
                    stdout,
                    "  warning: use an even pair count for gain decisions"
                )?;
            } else if base_first != ratios.len() - base_first {
                writeln!(
                    stdout,
                    "  warning: matching verified pairs are unevenly split between arm orders"
                )?;
            }
            if let (Some(min), Some(max)) = (
                ratios.iter().copied().reduce(f64::min),
                ratios.iter().copied().reduce(f64::max),
            ) {
                let mean = (ratios.iter().map(|ratio| ratio.ln()).sum::<f64>()
                    / ratios.len() as f64)
                    .exp();
                writeln!(
                    stdout,
                    "  paired head/base prove time {mean:.4}x geometric mean ({min:.4}–{max:.4}x)"
                )?;
            } else {
                writeln!(
                    stdout,
                    "  paired prove time unavailable: no matching verified pairs"
                )?;
            }
        }
        stdout.flush()?;
        if failures != 0 {
            return Err(format!("{failures} benchmark sample(s) failed").into());
        }
        Ok(())
    }
}

impl Sample<'_> {
    fn paired_prove_ratio(&self, other: &Self) -> Option<f64> {
        if self.index != other.index {
            return None;
        }
        let (base, head) = match (self.arm, other.arm) {
            (Some(Arm::Base), Some(Arm::Head)) => (self, other),
            (Some(Arm::Head), Some(Arm::Base)) => (other, self),
            _ => return None,
        };
        let base_metrics = base.metrics.as_ref()?;
        let head_metrics = head.metrics.as_ref()?;
        if base.comparison_identity != head.comparison_identity
            || base.architecture != head.architecture
            || base.features != head.features
            || base.build_profile != head.build_profile
            || base_metrics.configuration_mask != head_metrics.configuration_mask
            || base_metrics.program_mode != head_metrics.program_mode
            || base_metrics.descriptor != head_metrics.descriptor
            || base_metrics.trace_cycles != head_metrics.trace_cycles
            || base_metrics.padded_cycles != head_metrics.padded_cycles
            || base_metrics.log_k_ram != head_metrics.log_k_ram
            || base_metrics.prove_ns == 0
            || head_metrics.prove_ns == 0
        {
            return None;
        }
        Some(head_metrics.prove_ns as f64 / base_metrics.prove_ns as f64)
    }
}

fn spread(mut values: Vec<f64>) -> Option<[f64; 3]> {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    let hi = *values.get(middle)?;
    let lo = values.get((values.len() - 1) / 2)?;
    Some([lo.midpoint(hi), *values.first()?, *values.last()?])
}

fn time_output(stderr: &str, mac: bool) -> (Option<u64>, String) {
    let mut peak = None;
    let mut diagnostic = Vec::new();
    for line in stderr.lines() {
        let value = if mac {
            line.trim()
                .strip_suffix("maximum resident set size")
                .map(str::trim)
        } else {
            line.strip_prefix("bench_peak_rss_kib=")
        };
        if let Some(value) = value {
            peak = value
                .parse::<u64>()
                .ok()
                .and_then(|rss| rss.checked_mul(if mac { 1 } else { 1024 }));
        } else {
            diagnostic.push(line);
        }
    }
    (peak, diagnostic.join("\n").trim().to_owned())
}
