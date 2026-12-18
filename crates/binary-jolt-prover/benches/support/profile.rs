//! Shared hook attribution and output for proof and fixture benchmarks.

#[cfg(feature = "allocative")]
use allocative::Allocative;
use std::{collections::BTreeMap, time::Duration};

pub const BATCHES: [&str; 8] = [
    "spartan.outer",
    "router.slots",
    "router.cycles",
    "memory.read",
    "memory.image",
    "memory.value",
    "memory.bytecode",
    "reduce.cycles",
];

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum Phase {
    Prepare,
    Rounds,
    Finish,
    Extract,
    Park,
    Driver,
    WarmPrepare,
}
impl Phase {
    pub const TIMED: [Self; 5] = [
        Self::Prepare,
        Self::Rounds,
        Self::Finish,
        Self::Extract,
        Self::Park,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::Rounds => "rounds",
            Self::Finish => "finish",
            Self::Extract => "extract",
            Self::Park => "park",
            Self::Driver => "driver",
            Self::WarmPrepare => "warm_prepare",
        }
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct ProfileDetail {
    pub member: &'static str,
    pub phase: Phase,
    pub round: Option<usize>,
    pub elapsed: Duration,
}

/// Member-phase totals contain their indexed rounds. `TimedGroup` records shared
/// group work; remaining setup time is unattributed rather than distributed.
pub fn record_phases(
    prefix: &str,
    times: [Duration; Phase::TIMED.len()],
    details: Option<&[ProfileDetail]>,
    output: &mut BTreeMap<String, Duration>,
) {
    let mut phases = BTreeMap::new();
    for (phase, elapsed) in Phase::TIMED.into_iter().zip(times) {
        let _ = phases.insert(format!("{prefix}_{}", phase.label()), elapsed);
    }
    let Some(details) = details else {
        output.extend(phases);
        return;
    };
    let mut attributed = [Duration::ZERO; Phase::TIMED.len()];
    for detail in details {
        let member = detail.member.split('<').next().unwrap_or(detail.member);
        let member = member.rsplit("::").next().unwrap_or(member);
        *phases
            .entry(format!("{prefix}_{member}_{}", detail.phase.label()))
            .or_default() += detail.elapsed;
        if let Some(round) = detail.round {
            *phases
                .entry(format!("{prefix}_{member}_round{round}"))
                .or_default() += detail.elapsed;
        }
        if let Some(total) = attributed.get_mut(detail.phase.index()) {
            *total += detail.elapsed;
        }
    }
    for ((phase, total), attributed) in Phase::TIMED.into_iter().zip(times).zip(attributed) {
        let _ = phases.insert(
            format!("{prefix}_unattributed_{}", phase.label()),
            total.saturating_sub(attributed),
        );
    }
    output.extend(phases);
}

#[derive(Default)]
pub struct Reporter {
    observations: BTreeMap<String, Vec<Duration>>,
}

impl Reporter {
    pub fn record(&mut self, phases: BTreeMap<String, Duration>) {
        for (phase, elapsed) in phases {
            self.observations.entry(phase).or_default().push(elapsed);
        }
    }

    #[expect(
        clippy::print_stdout,
        reason = "benchmark phase samples are its output"
    )]
    pub fn sample(&mut self, context: &str, phases: BTreeMap<String, Duration>) {
        for (phase, elapsed) in &phases {
            println!(
                "sample {context} phase={phase} ms={:.6}",
                elapsed.as_secs_f64() * 1000.0
            );
        }
        self.record(phases);
    }

    /// Summarizes only samples that recorded each key; a missing hook is not zero time.
    pub fn summaries(self) -> impl Iterator<Item = (String, usize, f64, f64, f64)> {
        self.observations.into_iter().map(|(phase, values)| {
            let count = values.len();
            let (median, min, max) = summary(
                values
                    .into_iter()
                    .map(|value| value.as_secs_f64())
                    .collect(),
            );
            (phase, count, median, min, max)
        })
    }

    #[expect(
        clippy::print_stdout,
        reason = "benchmark phase summaries are its output"
    )]
    pub fn finish(self, context: &str) {
        for (phase, count, median, min, _) in self.summaries() {
            println!(
                "summary {context} phase={phase} samples={count} median_ms={:.6} min_ms={:.6}",
                median * 1000.0,
                min * 1000.0
            );
        }
    }

    #[expect(clippy::print_stdout, reason = "fixture profiles are benchmark output")]
    pub fn finish_ns_per_cycle(self, id: &str, cycles: f64) {
        for (phase, count, median, min, max) in self.summaries() {
            println!(
                "{id}/profile phase={phase} samples={count} median_ns={:.6} min_ns={:.6} max_ns={:.6}",
                median * 1e9 / cycles,
                min * 1e9 / cycles,
                max * 1e9 / cycles
            );
        }
    }
}

pub fn summary(mut values: Vec<f64>) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    let median = if values.len().is_multiple_of(2) {
        values[mid - 1].midpoint(values[mid])
    } else {
        values[mid]
    };
    (median, values[0], values[values.len() - 1])
}
