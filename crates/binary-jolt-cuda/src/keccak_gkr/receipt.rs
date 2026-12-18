//! Exclusive Keccak GKR graph timings. Freeze the work estimate before running the
//! fixture. No phase of the measurement changes its own time allowance.

use std::io::{Error, ErrorKind, Result as IoResult, Write};

use binary_jolt_keccak::{EventSchedule, Shape};
use serde_json::{json, Value};

mod draws;
use super::resident::diagnostics::DrawTiming;
use super::{partition_counts, Geometry, KeccakGkrError, SKIP};

#[cfg(test)]
mod tests;

const DEPTH: usize = 12;
const HEAD: usize = 4;
const PER_LAYER: usize = 10;
const TAIL: usize = HEAD + PER_LAYER * DEPTH;
const NODES: usize = TAIL + 5;
const KIB: u64 = 1024;
const MIB: u64 = KIB * KIB;

#[derive(Clone, Copy)]
pub struct Pass<'a> {
    pub head: &'a str,
    pub suite: &'a str,
    pub case: &'a str,
    pub cut: u64,
    pub generation: u64,
    pub index: u32,
    pub warm: bool,
}

/// CUDA event boundaries include the last node's end. Internal offsets use
/// the device clock relative to the start of their own node, in layer order.
#[derive(Clone, Copy)]
pub struct Timings<'a> {
    pub boundaries_ns: &'a [u64],
    /// Durations through publication of the 47 and 81 reduced fields.
    pub reductions_ns: &'a [u64],
    /// Product, skip and table stripe clear durations, one triple per layer.
    pub resets_ns: &'a [[u64; 3]],
    pub table_transcript_ns: &'a [[u64; 2]],
    pub trials: u64,
    pub draws: &'a [DrawTiming],
}

#[derive(Clone, Copy, Default)]
struct Cost {
    bytes: u64,
    full: u64,
    short: u64,
    nodes: usize,
    submissions: usize,
    sites: usize,
    fixed_ms: f64,
}

impl Cost {
    fn predicted_ms(self) -> f64 {
        let streaming = self.bytes as f64 / (0.65 * 1.79e9);
        let compute = (self.full as f64 + self.short as f64 / 6.0) / (0.60 * 136.3e6);
        streaming.max(compute)
            + 0.0015 * self.nodes as f64
            + 0.005 * self.submissions as f64
            + 0.004 * self.sites as f64
            + self.fixed_ms
    }
}

const IDS: [&str; 7] = [
    "walk", "products", "skips", "tables", "schedule", "records", "early",
];

pub struct Model {
    shape: Shape,
    short: Option<usize>,
    sponge: Option<usize>,
    stored: u64,
    fold_rows: Vec<u64>,
    costs: [Cost; 7],
    max_trials: u64,
}

impl Model {
    /// The GKR graph starts with resident inputs. Record production and hosted checks
    /// have no occurrences, history, placement volume or budget on this path.
    pub fn k1(
        shape: Shape,
        short: Option<usize>,
        sponge: Option<usize>,
    ) -> Result<Self, KeccakGkrError> {
        let mut model = Self {
            shape,
            short,
            sponge,
            stored: 0,
            fold_rows: Vec::new(),
            costs: [Cost::default(); 7],
            max_trials: 0,
        };
        if short.is_none() && sponge.is_none() {
            return Ok(model);
        }
        let sites = EventSchedule::shared(shape, 0)
            .and_then(EventSchedule::nonce_bits)
            .map_err(|_| KeccakGkrError::Order("native timing schedule"))?;
        model.max_trials = sites.iter().map(|bits| bits.nonce_bound()).sum();
        let geometry = Geometry::new(shape, partition_counts(shape, short, sponge)?)?;
        let mut groups = geometry.extent.groups;
        model.stored = u64::from(groups.stored);
        let blocks = u64::from(groups.blocks);
        loop {
            model.fold_rows.push(4 * u64::from(groups.stored));
            if groups.blocks == 1 {
                break;
            }
            groups = groups.folded();
        }
        model.fold_rows.extend([2, 1]);
        let rows = model.fold_rows.iter().sum::<u64>();
        let pairs = (rows - 1) / 2;
        let binds = rows - model.fold_rows[0];
        let d = DEPTH as u64;
        let u = 2 * model.stored;
        let w = 204_800 * model.stored;
        model.costs = [
            Cost {
                bytes: 26 * w,
                nodes: DEPTH + 1,
                ..Cost::default()
            },
            Cost {
                bytes: d * (w + 32 * KIB * u),
                full: d * u * (47 * 1601 + 160),
                short: d * u * 64 * 1600,
                nodes: DEPTH,
                ..Cost::default()
            },
            Cost {
                bytes: d * (w + 192 * KIB * u),
                full: d * u * 162 * 1605,
                short: d * u * 194 * 1600,
                nodes: DEPTH,
                ..Cost::default()
            },
            Cost {
                bytes: d * (w + 25_600 * (rows + 2 * binds + 1) + 160 * KIB * u),
                full: d * (9603 * pairs + 1600 * binds),
                nodes: 2 * DEPTH,
                ..Cost::default()
            },
            Cost {
                bytes: 2 * w + 88 * MIB,
                full: 150 * 512 * model.stored
                    + 16 * d * 2047
                    + d * (40_000 + 200 * 2 * blocks)
                    + 500_000,
                nodes: HEAD + 5 * DEPTH + 4,
                submissions: 1,
                sites: sites.len(),
                ..Cost::default()
            },
            Cost::default(),
            Cost::default(),
        ];
        Ok(model)
    }

    fn measure(&self, t: Timings<'_>) -> IoResult<[Charge; 7]> {
        let mut charges = [const { Charge::new() }; 7];
        let occupied = self.stored != 0;
        let layers = if occupied { DEPTH } else { 0 };
        let rounds = self.shape.y_vars() - SKIP;
        let boundaries = if occupied { NODES + 1 } else { 0 };
        if t.boundaries_ns.len() != boundaries
            || t.reductions_ns.len() != 2 * layers
            || t.resets_ns.len() != layers
            || t.table_transcript_ns.len() != rounds * layers
            || !(self.costs[4].sites as u64..=self.max_trials).contains(&t.trials)
        {
            return Err(invalid(
                "missing or unexpected Keccak GKR markers or grind trials",
            ));
        }
        let [walk, products, skips, tables, schedule, ..] = &mut charges;
        for (node, pair) in t.boundaries_ns.windows(2).enumerate() {
            let (start, end) = (pair[0], pair[1]);
            if start >= end {
                return Err(invalid("non-increasing Keccak GKR event boundaries"));
            }
            if node == TAIL {
                walk.add(node, start, end);
            } else if !(HEAD..TAIL).contains(&node) {
                schedule.add(node, start, end);
            } else {
                let layer = (node - HEAD) / PER_LAYER;
                let op = (node - HEAD) % PER_LAYER + 1;
                match op {
                    1 => walk.add(node, start, end),
                    3 => products.add(node, start, end),
                    5 => skips.add(node, start, end),
                    2 | 4 | 6 => {
                        let mut reset_start = start;
                        if op != 2 {
                            let offset = t.reductions_ns[2 * layer + usize::from(op == 6)];
                            if offset == 0 || offset >= end - start {
                                return Err(invalid("Keccak GKR reduction outside its node"));
                            }
                            reset_start += offset;
                            let producer = if op == 4 { &mut *products } else { &mut *skips };
                            producer.span(node, start, reset_start, "reduction");
                        }
                        let reset = t.resets_ns[layer][op / 2 - 1];
                        if reset == 0 || reset >= end - reset_start {
                            return Err(invalid("missing or out-of-node Keccak GKR stripe reset"));
                        }
                        let incoming = match op {
                            2 => &mut *products,
                            4 => &mut *skips,
                            _ => &mut *tables,
                        };
                        let resumed = reset_start + reset;
                        incoming.span(node, reset_start, resumed, "stripe_reset");
                        schedule.add(node, resumed, end);
                        schedule.subtracted_ns += resumed - start;
                    }
                    7 => tables.add(node, start, end),
                    8 => {
                        let mut at = 0;
                        for &[begin, stop] in
                            &t.table_transcript_ns[layer * rounds..(layer + 1) * rounds]
                        {
                            if begin <= at || begin >= stop || stop >= end - start {
                                return Err(invalid("overlapping or missing table phase"));
                            }
                            tables.add(node, start + at, start + begin);
                            schedule.span(node, start + begin, start + stop, "transcript");
                            tables.subtracted_ns += stop - begin;
                            at = stop;
                        }
                        tables.add(node, start + at, end);
                    }
                    _ => schedule.add(node, start, end),
                }
            }
        }
        Ok(charges)
    }

    /// Verify the measured split points on the bounded instrumented replay.
    /// Sanitizer slowdown has no bearing on interval ownership.
    pub fn assert_ownership(&self, t: Timings<'_>) -> IoResult<()> {
        let charges = self.measure(t)?;
        let [_, products, skips, tables, schedule, _, _] = &charges;
        if t.boundaries_ns.len() != NODES + 1 {
            return Err(invalid("expected an occupied Keccak GKR replay"));
        }
        let rounds = self.shape.y_vars() - SKIP;
        for (layer, resets) in t.resets_ns.iter().enumerate() {
            let first = HEAD + layer * PER_LAYER;
            for (i, owner) in [products, skips, tables].into_iter().enumerate() {
                let node = first + 1 + 2 * i;
                let base = t.boundaries_ns[node];
                let at = if i == 0 {
                    base
                } else {
                    base + t.reductions_ns[2 * layer + i - 1]
                };
                if i > 0 && ![products, skips][i - 1].owns(node, base, at, "reduction") {
                    return Err(invalid("wrong final reduction owner"));
                }
                let stop = at + resets[i];
                if !owner.owns(node, at, stop, "stripe_reset")
                    || !schedule.owns(node, stop, t.boundaries_ns[node + 1], "node")
                {
                    return Err(invalid("wrong stripe reset owner"));
                }
            }
            let node = first + 7;
            let base = t.boundaries_ns[node];
            let mut at = base;
            for &[begin, end] in &t.table_transcript_ns[layer * rounds..(layer + 1) * rounds] {
                if !tables.owns(node, at, base + begin, "node")
                    || !schedule.owns(node, base + begin, base + end, "transcript")
                {
                    return Err(invalid("wrong table transcript owner"));
                }
                at = base + end;
            }
            if !tables.owns(node, at, t.boundaries_ns[node + 1], "node") {
                return Err(invalid("missing terminal table bind"));
            }
        }
        if charges.iter().map(|c| c.ns).sum::<u64>() != t.boundaries_ns[NODES] - t.boundaries_ns[0]
        {
            return Err(invalid("exclusive intervals do not cover Keccak GKR"));
        }
        Ok(())
    }

    /// Writes the seven rows and their GKR subtotal even on a failed time gate.
    /// Invalid measurements cannot produce a qualification receipt.
    pub fn write_jsonl(
        &self,
        sink: &mut impl Write,
        pass: Pass<'_>,
        t: Timings<'_>,
    ) -> IoResult<bool> {
        let charges = self.measure(t)?;
        let rounds = self.shape.y_vars() - SKIP;
        let mut occurrences = [
            DEPTH + 1,
            DEPTH * 3,
            DEPTH * 3,
            DEPTH * (3 + rounds),
            self.costs[4].nodes + DEPTH * rounds,
            0,
            0,
        ];
        if self.stored == 0 {
            occurrences.fill(0);
        }
        let elapsed = charges.iter().map(|charge| charge.ns).sum::<u64>();
        let wall = match t.boundaries_ns {
            [] => 0,
            [start, .., end] => end - start,
            [_] => return Err(invalid("missing graph end")),
        };
        if elapsed != wall
            || charges
                .iter()
                .zip(occurrences)
                .any(|(charge, expected)| charge.intervals.len() != expected)
        {
            return Err(invalid("Keccak GKR interval ownership mismatch"));
        }
        let mut row = json!({
            "head": pass.head, "suite": pass.suite, "case": pass.case, "cut": pass.cut,
            "generation": pass.generation, "pass": pass.index, "warm": pass.warm,
            "instrumented": true, "s": self.short.unwrap_or_default(),
            "p": self.sponge.unwrap_or_default(), "short_present": self.short.is_some(),
            "sponge_present": self.sponge.is_some(), "n": self.shape.n_log(),
            "S": self.stored, "U": 2 * self.stored, "h": 0, "Q": 0, "H": 0,
            "fold_rows": self.fold_rows, "overlap_ns": 0,
        });
        let mut predicted = 0.0;
        let mut passed = true;
        for (i, charge) in charges.iter().enumerate() {
            let cost = self.costs[i];
            let ms = cost.predicted_ms();
            let ok = !pass.warm || charge.ns as f64 <= 2e6 * ms;
            passed &= ok;
            predicted += ms;
            let mut group = row.clone();
            group["stage"] = json!(format!("cuda.keccak.{}", IDS[i]));
            group["group"] = json!(IDS[i]);
            group["active"] = json!(cost.nodes > 0);
            group["nodes"] = json!(cost.nodes);
            group["submissions"] = json!(cost.submissions);
            group["expected_occurrences"] = json!(occurrences[i]);
            group["completed_occurrences"] = json!(charge.intervals.len());
            group["grind_sites"] = json!(cost.sites);
            group["actual_trials"] = json!(if cost.sites > 0 { t.trials } else { 0 });
            group["bytes"] = json!(cost.bytes);
            group["full_products"] = json!(cost.full);
            group["short_clmuls"] = json!(cost.short);
            group["fixed_ms"] = json!(cost.fixed_ms);
            group["predicted_ms"] = json!(ms);
            group["limit_ms"] = json!(2.0 * ms);
            group["exclusive_ns"] = json!(charge.ns);
            group["subtracted_ns"] = json!(charge.subtracted_ns);
            group["intervals"] = json!(charge.intervals);
            if cost.sites > 0 && !t.draws.is_empty() {
                group["draw_profile"] = draws::profile(t.draws, cost.sites, t.trials)?;
            }
            group["passed"] = json!(ok);
            writeln!(sink, "{group}")?;
        }
        passed &= !pass.warm || elapsed as f64 <= 2e6 * predicted;
        row["stage"] = json!("cuda.keccak.k1");
        row["group"] = json!("k1");
        row["subtotal"] = json!(true);
        row["predicted_ms"] = json!(predicted);
        row["limit_ms"] = json!(2.0 * predicted);
        row["exclusive_ns"] = json!(elapsed);
        row["node_boundaries_ns"] = json!(t.boundaries_ns);
        row["passed"] = json!(passed);
        writeln!(sink, "{row}")?;
        Ok(passed)
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, reason)
}

struct Charge {
    ns: u64,
    subtracted_ns: u64,
    intervals: Vec<Value>,
}

impl Charge {
    const fn new() -> Self {
        Self {
            ns: 0,
            subtracted_ns: 0,
            intervals: Vec::new(),
        }
    }

    fn add(&mut self, node: usize, start: u64, end: u64) {
        self.span(node, start, end, "node");
    }

    fn span(&mut self, node: usize, start: u64, end: u64, kind: &str) {
        self.ns += end - start;
        self.intervals.push(json!({
            "node": node, "id": self.intervals.len(), "start_ns": start, "end_ns": end, "kind": kind,
        }));
    }

    fn owns(&self, node: usize, start: u64, end: u64, kind: &str) -> bool {
        self.intervals.iter().any(|span| {
            span["node"] == node
                && span["kind"] == kind
                && span["start_ns"] == start
                && span["end_ns"] == end
        })
    }
}
