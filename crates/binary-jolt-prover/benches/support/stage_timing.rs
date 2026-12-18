//! Per-proof wall time of the prover's `rv64i.*`, `mext.*` and `bitz.*` tracing spans.
//!
//! [`StageTiming::scoped`] installs a thread-local subscriber whose layer times every span
//! opened under one of those spans on the same thread. Each key gives
//! the path from that root, such as `rv64i.open/whir.later_rounds/whir.proof_of_work`.
//! Spans on other threads qualify for timing only as roots. A key's
//! `wall_s` sums its spans' lives from creation to close, `count` how many closed, and
//! `self_s` its exclusive time: `wall_s` less the `wall_s` of its direct children, the
//! keys one segment below it.

#[path = "rusage.rs"]
pub mod rusage;

use rusage::{
    stage_cpu::{CpuState, PendingCpu},
    Error as CpuError, Sample, Usage,
};
use std::fmt::{Debug, Write as _};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use tracing::field::{Field, Visit};
use tracing::span::Record;
use tracing::span::{Attributes, Id};
use tracing::{Dispatch, Subscriber};
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::{Context, Layer, Layered, SubscriberExt as _};
use tracing_subscriber::registry::{LookupSpan, Registry};

const ROOT: &str = "rv64i.";

/// One open span's clocks, kept in its registry extensions.
struct Open {
    key: Arc<str>,
    created: Instant,
    entered: Option<Instant>,
    depth: usize,
    cpu_root: bool,
    cpu_pending: Option<PendingCpu>,
    grind: Option<usize>,
    site: Site,
    boundary: bool,
    active: Option<Active>,
}

#[derive(Clone, Copy, Default)]
pub struct Total {
    pub wall: Duration,
    pub count: u64,
}

/// Totals per key, in the order keys were first opened.
pub type Totals = Vec<(Arc<str>, Total)>;

#[derive(Default)]
struct GrindFields {
    phase: Option<String>,
    level: Option<u64>,
    round: Option<u64>,
    bits: Option<u64>,
    nonce: Option<u64>,
}

impl Visit for GrindFields {
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "level" => self.level = Some(value),
            "round" => self.round = Some(value),
            "bits" => self.bits = Some(value),
            "nonce" => self.nonce = Some(value),
            _ => {}
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "phase" {
            self.phase = Some(format!("{value:?}"));
        }
    }
}

struct Grinding {
    path: Arc<str>,
    fields: GrindFields,
    search: Option<Duration>,
    transaction: Option<Duration>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Site {
    pub phase: Option<String>,
    pub level: Option<u64>,
    pub round: Option<u64>,
    pub bits: Option<u64>,
}

impl Visit for Site {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "phase" {
            self.phase = Some(value.to_owned());
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "level" => self.level = Some(value),
            "round" => self.round = Some(value),
            "bits" => self.bits = Some(value),
            _ => {}
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "phase" {
            self.phase = Some(format!("{value:?}"));
        }
    }
}

impl Site {
    fn segment(&self, name: &str) -> String {
        if name != "whir.site" {
            return name.to_owned();
        }
        let mut segment = name.to_owned();
        if let Some(phase) = &self.phase {
            let _ = write!(segment, "[phase={phase}]");
        }
        for (key, value) in [
            ("level", self.level),
            ("round", self.round),
            ("bits", self.bits),
        ] {
            if let Some(value) = value {
                let _ = write!(segment, "[{key}={value}]");
            }
        }
        segment
    }
}

/// One entered interval, not a span's potentially overlapping lifetime.
#[derive(Clone, Debug)]
pub struct Observation {
    pub sequence: u64,
    pub path: Arc<str>,
    pub site: Site,
    pub start: Duration,
    pub end: Duration,
}

struct Active {
    sequence: u64,
    start: Duration,
}

#[derive(Default)]
struct State {
    totals: Totals,
    grinding: Vec<Grinding>,
    observing: bool,
    origin: Option<Instant>,
    sequence: u64,
    observations: Vec<Observation>,
}

#[derive(Clone, Default)]
pub struct StageTiming {
    observations: Arc<Mutex<State>>,
    cpu: Option<Arc<Mutex<CpuState>>>,
}

/// Raw process CPU boundaries for one exclusive top-level stage entry.
#[derive(Clone)]
pub struct CpuInterval {
    pub start: Result<Sample, CpuError>,
    pub end: Result<Sample, CpuError>,
    pub usage: Result<Usage, CpuError>,
}

pub struct CpuTotal {
    pub usage: Result<Usage, CpuError>,
    pub host_busy: Duration,
    pub intervals: Vec<CpuInterval>,
}

pub type CpuTotals = Vec<(Arc<str>, CpuTotal)>;

impl StageTiming {
    fn subscriber(&self) -> Layered<Recorder, Registry> {
        static INACTIVE: OnceLock<[Dispatch; 2]> = OnceLock::new();
        // Two retained OFF registrations disable the single-dispatcher shortcut even
        // between scopes, without raising the global max level during initialization.
        // That shortcut uses the registering thread's default, which may be untraced.
        let _ = INACTIVE.get_or_init(|| {
            std::array::from_fn(|_| Dispatch::new(Registry::default().with(LevelFilter::OFF)))
        });
        Registry::default().with(Recorder(self.clone()))
    }

    pub fn scoped_with_cpu(run: impl FnOnce()) -> Self {
        let timing = Self {
            cpu: Some(Arc::default()),
            ..Self::default()
        };
        let subscriber = timing.subscriber();
        tracing::subscriber::with_default(subscriber, run);
        timing
    }

    /// Runs `run` with the recording subscriber as this thread's default.
    pub fn scoped(run: impl FnOnce()) -> Self {
        let timing = Self::default();
        timing.in_scope(run);
        timing
    }

    /// Uses this collector as a thread-local subscriber.
    pub fn in_scope(&self, run: impl FnOnce()) {
        let subscriber = self.subscriber();
        tracing::subscriber::with_default(subscriber, run);
    }

    /// Starts one instrumented proof. Normal runs never construct this
    /// subscriber or call this method.
    pub fn observe(&self) {
        let mut state = self
            .observations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *state = State {
            observing: true,
            origin: Some(Instant::now()),
            ..State::default()
        };
    }

    /// Keeps collection active through checked serialization, including its error path.
    pub fn serialized<R>(&self, serialize: impl FnOnce() -> R) -> (R, Totals, Vec<Observation>) {
        let result = serialize();
        (result, self.take(), self.take_observations())
    }

    /// The totals since the last take.
    pub fn take(&self) -> Totals {
        std::mem::take(
            &mut self
                .observations
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .totals,
        )
    }

    /// Ordered CPU searches for one proof. Opening transactions include snapshot
    /// preparation, nonce absorption and the check draw; front-end records time only the search.
    /// `minimum_candidates` is the least nonce plus one, not parallel hash work.
    pub fn take_grinding_json(&self) -> String {
        let sites = std::mem::take(
            &mut self
                .observations
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .grinding,
        );
        let mut json = String::from("[");
        for (site, grind) in sites.into_iter().enumerate() {
            let fields = grind.fields;
            let number = |value: Option<u64>| value.map_or("null".into(), |v| v.to_string());
            let seconds = |value: Option<Duration>| {
                value.map_or("null".into(), |v| format!("{:.9}", v.as_secs_f64()))
            };
            let _ = write!(
                json,
                "{}{{\"site\":{site},\"path\":{:?},\"family\":\"{}\",\"phase\":{},\"level\":{},\"round\":{},\"bits\":{},\"execution\":\"cpu\",\"nonce\":{},\"minimum_candidates\":{},\"hash_count\":null,\"search_s\":{},\"transaction_s\":{}}}",
                if site == 0 { "" } else { "," },
                grind.path,
                if fields.phase.is_some() { "opening" } else { "front_end" },
                fields.phase.map_or("null".into(), |phase| format!("{phase:?}")),
                number(fields.level),
                number(fields.round),
                number(fields.bits),
                number(fields.nonce),
                number(fields.nonce.map(|nonce| nonce + 1)),
                seconds(grind.search),
                seconds(grind.transaction),
            );
        }
        json.push(']');
        json
    }

    pub fn take_observations(&self) -> Vec<Observation> {
        let mut state = self
            .observations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.observing = false;
        let mut observations = std::mem::take(&mut state.observations);
        observations.sort_by_key(|each| each.sequence);
        observations
    }

    /// Checks caller boundaries and grinding site metadata.
    pub fn check_observations(rows: &[Observation]) -> Result<(), String> {
        for name in [
            "rv64i.spartan.outer",
            "rv64i.memory.read",
            "rv64i.reduce.cycles",
            "rv64i.open",
        ] {
            if !rows.iter().any(|row| row.path.as_ref() == name) {
                return Err(format!("missing entered phase boundary {name}"));
            }
        }
        for row in rows {
            if row.end < row.start {
                return Err(format!("phase ended before entry at {}", row.path));
            }
            if row.path.ends_with("whir.proof_of_work") {
                let prefix = format!("{}/whir.site[", row.path);
                let has_site = rows.iter().any(|site| {
                    site.path.starts_with(&prefix)
                        && site.start >= row.start
                        && site.end <= row.end
                        && site.site.phase.is_some()
                        && site.site.level.is_some()
                        && site.site.round.is_some()
                        && site.site.bits.is_some()
                });
                if !has_site {
                    return Err(format!(
                        "grinding site has incomplete PCS metadata at {}",
                        row.path
                    ));
                }
            }
        }
        Ok(())
    }

    fn begin(&self) -> Option<Active> {
        let (origin, sequence) = {
            let mut state = self
                .observations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if !state.observing {
                return None;
            }
            let origin = state.origin?;
            let sequence = state.sequence;
            state.sequence += 1;
            (origin, sequence)
        };
        Some(Active {
            sequence,
            start: origin.elapsed(),
        })
    }

    fn end(&self, active: Active, path: Arc<str>, site: Site) {
        let origin = {
            let state = self
                .observations
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.origin.filter(|_| state.observing)
        };
        let Some(origin) = origin else {
            return;
        };
        let end = origin.elapsed();
        let row = Observation {
            sequence: active.sequence,
            path,
            site,
            start: active.start,
            end,
        };
        self.observations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .observations
            .push(row);
    }

    fn with(&self, key: &Arc<str>, update: impl FnOnce(&mut Total)) {
        let mut observations = self
            .observations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let totals = &mut observations.totals;
        let index = totals
            .iter()
            .position(|(each, _)| each == key)
            .unwrap_or_else(|| {
                totals.push((Arc::clone(key), Total::default()));
                totals.len() - 1
            });
        update(&mut totals[index].1);
    }

    fn grind(&self, path: Arc<str>, fields: GrindFields) -> usize {
        let mut observations = self
            .observations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let index = observations.grinding.len();
        observations.grinding.push(Grinding {
            path,
            fields,
            search: None,
            transaction: None,
        });
        index
    }

    fn with_grind(&self, index: usize, update: impl FnOnce(&mut Grinding)) {
        let mut observations = self
            .observations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(grind) = observations.grinding.get_mut(index) {
            update(grind);
        }
    }
}

/// Each key's wall less its direct children's walls, saturating at zero.
pub fn exclusive(totals: &[(Arc<str>, Total)]) -> Vec<Duration> {
    totals
        .iter()
        .map(|(key, total)| {
            let children = totals
                .iter()
                .filter(|(child, _)| {
                    child
                        .strip_prefix(&**key)
                        .and_then(|rest| rest.strip_prefix('/'))
                        .is_some_and(|name| !name.contains('/'))
                })
                .map(|(_, child)| child.wall)
                .sum();
            total.wall.saturating_sub(children)
        })
        .collect()
}

/// An unavailable stage makes the checksum unavailable; absence of stage entries
/// leaves the full process interval explicitly unattributed at the caller.
pub fn cpu_sum(totals: &CpuTotals) -> Result<Usage, CpuError> {
    totals.iter().try_fold(Usage::default(), |sum, (_, total)| {
        total.usage.clone().map(|usage| sum.combined(usage))
    })
}

pub fn cpu_json(totals: &CpuTotals) -> String {
    let mut json = String::from("{");
    for (index, (key, total)) in totals.iter().enumerate() {
        let intervals = total
            .intervals
            .iter()
            .map(|interval| {
                format!(
                    "{{\"start\":{},\"end\":{},\"cpu\":{}}}",
                    rusage::sample_json(&interval.start),
                    rusage::sample_json(&interval.end),
                    rusage::usage_json(&interval.usage),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let _ = write!(json,
            "{}{}:{{\"attribution\":\"disjoint_top_level_process_rusage\",\"host_cpu_s\":{},\"host_cpu\":{},\"host_busy_s\":{:.9},\"host_busy_scope\":\"top_level_entered_wall_including_waits\",\"worker_busy_s\":null,\"wait_wall_s\":null,\"raw_intervals\":[{}]}}",
            if index == 0 { "" } else { "," },
            rusage::quote(key),
            total.usage.as_ref().map_or_else(|_| "null".to_owned(), |usage| format!("{:.9}", usage.total)),
            rusage::usage_json(&total.usage), total.host_busy.as_secs_f64(), intervals,
        );
    }
    json.push('}');
    json
}

struct Recorder(StageTiming);

include!("stage_timing/recorder.rs");
