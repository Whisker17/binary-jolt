//! Nested device-clock spans explain the exclusive event charges. They are
//! never added to elapsed time or used to compute an allowance.

use std::collections::BTreeMap;

use binary_jolt_keccak::Phase;
use serde_json::{json, Value};

use super::{invalid, IoResult, Timings, HEAD, PER_LAYER, SKIP, TAIL};
use crate::keccak_gkr::resident::diagnostics::{Diagnostics, DrawTiming};

impl<'a> Timings<'a> {
    pub fn from_drain(boundaries_ns: &'a [u64], drain: &'a Diagnostics) -> Self {
        Self {
            boundaries_ns,
            reductions_ns: &drain.reductions_ns,
            resets_ns: &drain.resets_ns,
            table_transcript_ns: &drain.table_transcript_ns,
            trials: drain.trials,
            draws: &drain.draws,
        }
    }
}

struct Site {
    name: &'static str,
    node: usize,
    layer: Option<usize>,
    round: Option<usize>,
}

impl Site {
    fn locate(phase: Phase) -> IoResult<Self> {
        let layer_node = |layer| HEAD + layer * PER_LAYER;
        let (name, node, layer, round) = match phase {
            Phase::InitialVector => ("initial", 3, None, None),
            Phase::Product { layer } => ("product", layer_node(layer) + 3, Some(layer), None),
            Phase::PackSegment { layer, round } => {
                let (name, op) = if round < SKIP {
                    ("skip", 5)
                } else {
                    ("table", 7)
                };
                (name, layer_node(layer) + op, Some(layer), Some(round))
            }
            Phase::Position { layer, round } => {
                ("position", layer_node(layer) + 8, Some(layer), Some(round))
            }
            Phase::Beta { layer } => ("beta", layer_node(layer) + 9, Some(layer), None),
            Phase::MiddleRound { round } => ("middle", TAIL + 1, None, Some(round)),
            Phase::InputPack { round } => ("input_pack", TAIL + 4, None, Some(round)),
            Phase::InputSlot { round } => ("input_slot", TAIL + 4, None, Some(round)),
            Phase::SliceVector => ("slices", TAIL + 4, None, None),
            Phase::NativeLabel
            | Phase::NativeShape
            | Phase::OutputLanes
            | Phase::FirstScalar
            | Phase::Terminal { .. }
            | Phase::MiddleWord
            | Phase::Slices => return Err(invalid("non-draw phase in Keccak GKR draw profile")),
        };
        Ok(Self {
            name,
            node,
            layer,
            round,
        })
    }
}

#[derive(Default)]
struct Totals {
    sites: usize,
    retries: u64,
    trials: u64,
    prepare: u64,
    search: u64,
    finish: u64,
}

impl Totals {
    fn add(&mut self, d: &DrawTiming) {
        self.sites += 1;
        self.retries += d.batches - 1;
        self.trials += d.trials;
        self.prepare += d.search_ns - d.start_ns;
        self.search += d.protected_ns - d.search_ns;
        self.finish += d.end_ns - d.protected_ns;
    }

    fn json(&self) -> Value {
        json!({
            "sites": self.sites, "extra_batches": self.retries, "trials": self.trials,
            "prepare_ns": self.prepare, "search_and_commit_ns": self.search,
            "squeeze_and_filter_ns": self.finish,
            "draw_ns": self.prepare + self.search + self.finish,
        })
    }
}

pub(super) fn profile(draws: &[DrawTiming], expected: usize, trials: u64) -> IoResult<Value> {
    if draws.len() != expected {
        return Err(invalid("missing Keccak GKR draw intervals"));
    }
    let mut phases = BTreeMap::<_, Totals>::new();
    let mut total = Totals::default();
    let mut spans = Vec::with_capacity(expected);
    let mut previous = None;
    for (index, d) in draws.iter().enumerate() {
        let site = Site::locate(d.phase)?;
        phases.entry(site.name).or_default().add(d);
        total.add(d);
        // Only consecutive draws within the same kernel share a meaningful
        // inter-draw gap. Across launches use the existing event boundaries.
        let gap = previous.and_then(|(node, end)| (node == site.node).then(|| d.start_ns - end));
        spans.push(json!({
            "index": index, "node": site.node, "phase": site.name,
            "layer": site.layer, "round": site.round, "grid_x": d.blocks,
            "bits": d.bits, "trials": d.trials, "batches": d.batches,
            "previous_gap_ns": gap,
            "prepare_ns": d.search_ns - d.start_ns,
            "search_and_commit_ns": d.protected_ns - d.search_ns,
            "squeeze_and_filter_ns": d.end_ns - d.protected_ns,
            "draw_ns": d.end_ns - d.start_ns,
        }));
        previous = Some((site.node, d.end_ns));
    }
    if total.trials != trials {
        return Err(invalid("Keccak GKR draw trial total mismatch"));
    }
    let phases: BTreeMap<_, _> = phases
        .into_iter()
        .map(|(name, values)| (name, values.json()))
        .collect();
    Ok(json!({
        "clock": "globaltimer", "nested": true,
        "total": total.json(), "by_phase": phases, "sites": spans,
    }))
}
