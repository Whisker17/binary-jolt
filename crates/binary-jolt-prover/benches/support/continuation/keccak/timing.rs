use super::BenchResult;
use std::{
    collections::BTreeMap,
    io::Error as IoError,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};
use tracing::{span::Id, Subscriber};
use tracing_subscriber::{layer::Context, registry::LookupSpan, Layer};

const CATEGORIES: [&str; 4] = ["native", "record", "glue", "pcs"];

#[derive(Clone, Default)]
pub(super) struct WallTiming(Arc<Mutex<State>>);

#[derive(Default)]
struct State {
    recording: bool,
    clocks: [Clock; 4],
    classified: Clock,
    fault: Option<&'static str>,
}

#[derive(Clone, Copy, Default)]
struct Clock {
    active: usize,
    start: Option<Instant>,
    elapsed: Duration,
    count: u64,
}

pub(super) struct WallSample {
    pub(super) stage_wall_s: BTreeMap<&'static str, f64>,
    pub(super) span_counts: BTreeMap<&'static str, u64>,
    pub(super) classified_span_count: u64,
    pub(super) classified_union_s: f64,
    pub(super) cross_category_overlap_s: f64,
    pub(super) base_other_s: f64,
}

impl Clock {
    fn enter(&mut self, now: Instant) -> Result<(), &'static str> {
        if self.active == 0 {
            self.start = Some(now);
        }
        self.active = self.active.checked_add(1).ok_or("span nesting overflows")?;
        self.count = self.count.checked_add(1).ok_or("span count overflows")?;
        Ok(())
    }

    fn exit(&mut self, now: Instant) -> Result<(), &'static str> {
        self.active = self
            .active
            .checked_sub(1)
            .ok_or("span exits without entry")?;
        if self.active == 0 {
            let start = self.start.take().ok_or("active span lacks start")?;
            self.elapsed += now.duration_since(start);
        }
        Ok(())
    }

    fn idle(&self) -> bool {
        self.active == 0 && self.start.is_none()
    }
}

impl WallTiming {
    pub(super) fn begin(&self) -> BenchResult<()> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if state.recording || !state.classified.idle() || state.clocks.iter().any(|c| !c.idle()) {
            return Err("sample timing begins with active spans".into());
        }
        *state = State {
            recording: true,
            ..State::default()
        };
        Ok(())
    }

    pub(super) fn finish(&self, proof_s: f64) -> BenchResult<WallSample> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.recording {
            return Err("sample timing finishes without begin".into());
        }
        state.recording = false;
        if let Some(fault) = state.fault {
            return Err(IoError::other(fault).into());
        }
        if !state.classified.idle() || state.clocks.iter().any(|c| !c.idle()) {
            return Err("sample timing finishes with active spans".into());
        }
        let classified_union_s = state.classified.elapsed.as_secs_f64();
        let base_other_s = proof_s - classified_union_s;
        if !base_other_s.is_finite() || base_other_s < 0.0 {
            return Err("classified wall time exceeds the proof interval".into());
        }
        let sum = state
            .clocks
            .iter()
            .map(|clock| clock.elapsed)
            .sum::<Duration>();
        let overlap = sum
            .checked_sub(state.classified.elapsed)
            .ok_or("classified union exceeds category wall sum")?;
        Ok(WallSample {
            stage_wall_s: CATEGORIES
                .into_iter()
                .zip(state.clocks.map(|c| c.elapsed.as_secs_f64()))
                .collect(),
            span_counts: CATEGORIES
                .into_iter()
                .zip(state.clocks.map(|c| c.count))
                .collect(),
            classified_span_count: state.classified.count,
            classified_union_s,
            cross_category_overlap_s: overlap.as_secs_f64(),
            base_other_s,
        })
    }

    fn category(name: &str) -> Option<usize> {
        match name {
            "rv64i.keccak.witness.native" | "rv64i.keccak.reduction" => Some(0),
            "rv64i.keccak.record.prepare"
            | "rv64i.keccak.record.round"
            | "rv64i.keccak.record.finish"
            | "rv64i.keccak.record.outputs" => Some(1),
            "rv64i.keccak.inputs"
            | "rv64i.keccak.lanes"
            | "rv64i.keccak.routing"
            | "rv64i.keccak.boundary" => Some(2),
            "rv64i.commit" | "rv64i.open" => Some(3),
            _ => None,
        }
    }

    fn event(&self, category: usize, enter: bool) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.recording || state.fault.is_some() {
            return;
        }
        let now = Instant::now();
        let result = if enter {
            state.clocks[category]
                .enter(now)
                .and_then(|()| state.classified.enter(now))
        } else {
            state.clocks[category]
                .exit(now)
                .and_then(|()| state.classified.exit(now))
        };
        if let Err(error) = result {
            state.fault = Some(error);
        }
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for WallTiming {
    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(category) = ctx.span(id).and_then(|span| Self::category(span.name())) {
            self.event(category, true);
        }
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(category) = ctx.span(id).and_then(|span| Self::category(span.name())) {
            self.event(category, false);
        }
    }
}
