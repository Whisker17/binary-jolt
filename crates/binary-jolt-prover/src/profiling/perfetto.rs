//! Keep worker entries separate in the trace even when their union counts as one stage.

use super::{Profile, Sample, SpanRecord, KIB};
use serde::{ser::SerializeSeq, Serialize, Serializer};
use serde_json::{json, Result as JsonResult};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Result as IoResult, Write},
    path::Path,
    process,
    thread::{self, ThreadId},
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct Timeline {
    threads: HashMap<ThreadId, Track>,
    memory: Vec<(Instant, u64, u64)>,
}

#[derive(Default)]
struct Track {
    name: Option<String>,
    active: Vec<usize>,
    entries: Vec<Entry>,
}

struct Entry {
    id: usize,
    start: Instant,
    duration: Duration,
}

impl Track {
    // A tracing guard may exit before a newer guard. Perfetto requires a stack
    // per track, so put crossing entries on a separate lane without changing
    // their timestamps or splitting a single entry into multiple events.
    fn lanes<'a>(
        &'a self,
        spans: &'a [SpanRecord],
    ) -> impl Iterator<Item = (usize, &'a Entry)> + 'a {
        let mut lanes: Vec<Vec<(usize, Instant)>> = Vec::new();
        self.entries.iter().map(move |entry| {
            let end = entry.start + entry.duration;
            let parent = spans[entry.id].parent_id;
            let mut lane = None;
            for (index, stack) in lanes.iter_mut().enumerate() {
                while stack.last().is_some_and(|&(_, at)| at <= entry.start) {
                    let _ = stack.pop();
                }
                if stack.last().is_some_and(|&(_, at)| end > at) {
                    continue;
                }
                let _ = lane.get_or_insert(index);
                if parent.is_some_and(|id| stack.iter().rev().any(|&(open, _)| open == id)) {
                    lane = Some(index);
                    break;
                }
            }
            let index = lane.unwrap_or_else(|| {
                lanes.push(Vec::new());
                lanes.len() - 1
            });
            lanes[index].push((entry.id, end));
            (index, entry)
        })
    }
}

impl Timeline {
    pub(super) fn enter(&mut self, id: usize, start: Instant) {
        let thread = thread::current();
        let track = self.threads.entry(thread.id()).or_insert_with(|| Track {
            name: thread.name().map(str::to_owned),
            ..Track::default()
        });
        track.active.push(track.entries.len());
        track.entries.push(Entry {
            id,
            start,
            duration: Duration::ZERO,
        });
    }

    pub(super) fn exit(&mut self, id: usize, end: Instant) {
        if let Some(track) = self.threads.get_mut(&thread::current().id()) {
            if let Some(pos) = track
                .active
                .iter()
                .rposition(|&i| track.entries[i].id == id)
            {
                let entry = &mut track.entries[track.active.remove(pos)];
                entry.duration = end - entry.start;
            }
        }
    }

    pub(super) fn finish(&mut self, end: Instant) {
        for track in self.threads.values_mut() {
            for i in track.active.drain(..) {
                track.entries[i].duration = end - track.entries[i].start;
            }
        }
    }

    pub(super) fn sample(&mut self, sample: Sample) {
        let process = sample.process;
        if let (Some(phys), Some(rss)) = (process.phys_footprint_bytes, process.resident_bytes) {
            self.memory.push((sample.at, phys, rss));
        }
    }
}

impl Profile {
    pub fn write_perfetto_json(&self, path: &Path) -> IoResult<()> {
        Self::write_perfetto_profiles(path, &[self])
    }

    /// Write consecutive profiles on one clock, keeping their coverage totals separate.
    pub fn write_perfetto_profiles(path: &Path, profiles: &[&Self]) -> IoResult<()> {
        Self::write_perfetto_profiles_to(File::create(path)?, profiles)
    }

    /// Write consecutive profiles directly into an already-opened writer.
    pub fn write_perfetto_profiles_to(writer: impl Write, profiles: &[&Self]) -> IoResult<()> {
        let mut out = BufWriter::new(writer);
        write_trace(&mut out, profiles)?;
        out.flush()
    }
}

pub(super) fn write_trace(out: impl Write, profiles: &[&Profile]) -> JsonResult<()> {
    serde_json::to_writer(
        out,
        &Trace {
            unit: "ms",
            events: Events(profiles),
        },
    )
}

#[derive(Serialize)]
struct Trace<'a> {
    #[serde(rename = "displayTimeUnit")]
    unit: &'static str,
    #[serde(rename = "traceEvents")]
    events: Events<'a>,
}

struct Events<'a>(&'a [&'a Profile]);

impl Serialize for Events<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut events = serializer.serialize_seq(None)?;
        let Some(origin) = self
            .0
            .iter()
            .flat_map(|p| p.timeline.threads.values())
            .filter_map(|t| t.entries.first().map(|e| e.start))
            .min()
        else {
            return events.end();
        };
        let micros = |duration: Duration| duration.as_nanos() as f64 / 1_000.0;
        let ts = |at: Instant| micros(at - origin);
        let pid = process::id();
        let mut tids = HashMap::<ThreadId, Vec<usize>>::new();
        let mut next_tid = 1;
        for (profile_index, profile) in self.0.iter().enumerate() {
            for (thread, track) in &profile.timeline.threads {
                let thread_tids = tids.entry(*thread).or_default();
                for (lane, entry) in track.lanes(&profile.spans) {
                    if lane == thread_tids.len() {
                        thread_tids.push(next_tid);
                        let name = track
                            .name
                            .clone()
                            .unwrap_or_else(|| format!("worker {}", thread_tids[0]));
                        let name = if lane == 0 {
                            name
                        } else {
                            format!("{name} (overlap {lane})")
                        };
                        events.serialize_element(&json!({
                            "ph": "M", "name": "thread_name", "pid": pid, "tid": next_tid,
                            "args": {"name": name}
                        }))?;
                        next_tid += 1;
                    }
                    let tid = thread_tids[lane];
                    let span = &profile.spans[entry.id];
                    let cat = span
                        .name
                        .split_once('.')
                        .map_or(span.name, |(prefix, _)| prefix);
                    let mut args = json!({
                        "profile_index": profile_index,
                        "span_id": span.id,
                        "parent_id": span.parent_id,
                        "fields": span.fields,
                        "self_ms": span.self_ms,
                        "enters": span.enters,
                        "rss_delta_mib": span.metrics.rss_delta_bytes.map(|b| b as f64 / (KIB * KIB) as f64),
                    });
                    if !profile.omit_lifetime_peak {
                        args["max_phys_mib"] =
                            json!(span.metrics.max_phys_kib.map(|k| k as f64 / KIB as f64));
                    }
                    events.serialize_element(&json!({
                        "ph": "X", "name": span.name, "cat": cat,
                        "ts": ts(entry.start), "dur": micros(entry.duration),
                        "pid": pid, "tid": tid,
                        "args": args
                    }))?;
                }
            }
            for &(at, phys, rss) in &profile.timeline.memory {
                for (name, bytes) in [("phys_mib", phys), ("rss_mib", rss)] {
                    events.serialize_element(&json!({
                        "ph": "C", "name": name, "pid": pid, "ts": ts(at),
                        "args": {"value": bytes as f64 / (KIB * KIB) as f64}
                    }))?;
                }
            }
        }
        events.end()
    }
}
