use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet, HashSet},
    error::Error,
};

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_verifier::{
    admission::descriptor::{RecordKey, RegistrationDescriptor, INTEGER_SLOT},
    bitz::{
        auxiliary::AuxSource,
        plan::{domain_level_chains, AuxRoot, BitzVersion, Levels},
    },
    grinding::RoundBatch,
    test_utils::grind_audit::{
        exponent_geometry, m_bridge_schedules, m_pointer_ceiling,
        projection::bigint_bridge_ceiling, visit_sparse_domain, SparseRankCosts,
    },
};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::{
    binary::{phase_interval, Axes, RecordAxis},
    whir::{exponents, WhirRecords},
    Envelope,
};

#[derive(Clone)]
pub(super) struct SparseRecords {
    pub(super) outer: Vec<Value>,
    pub(super) slots: Vec<Value>,
    pub(super) tail: Option<Value>,
    pub(super) ranks: BTreeMap<usize, SparseRankCosts>,
}

type SparseKey = (SparseAxes, Vec<(usize, usize)>);
type SparseTraceKey = (usize, [RecordAxis; MOpcode::ALL.len()], Vec<(usize, usize)>);
type SparseTrace = ([Envelope; 2], SparseRankCosts);

#[derive(Default)]
pub(super) struct SparseCache {
    domains: BTreeMap<SparseKey, SparseRecords>,
    traces: BTreeMap<SparseTraceKey, SparseTrace>,
}

#[derive(Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SparseAxes(BTreeMap<usize, [RecordAxis; MOpcode::ALL.len()]>);

impl SparseAxes {
    pub(super) fn extend(&mut self, row: &RegistrationDescriptor) {
        let fields = row.fields();
        for trace in exponents(fields.sizes.trace_bits) {
            for (axis, class_id) in self.0.entry(trace).or_default().iter_mut().zip(0..) {
                axis.extend(
                    row,
                    trace,
                    RecordKey {
                        component_slot: INTEGER_SLOT,
                        class_id,
                    },
                );
            }
        }
    }

    pub(super) fn records(
        self,
        auxiliary: &[(usize, usize)],
        cache: &mut SparseCache,
    ) -> Result<SparseRecords, Box<dyn Error>> {
        match cache.domains.entry((self, auxiliary.to_vec())) {
            Entry::Occupied(entry) => Ok(entry.get().clone()),
            Entry::Vacant(entry) => {
                let (axes, auxiliary) = entry.key();
                let records = axes.project(auxiliary, &mut cache.traces)?;
                Ok(entry.insert(records).clone())
            }
        }
    }

    fn project(
        &self,
        auxiliary: &[(usize, usize)],
        traces: &mut BTreeMap<SparseTraceKey, SparseTrace>,
    ) -> Result<SparseRecords, Box<dyn Error>> {
        let mut records = SparseRecords {
            outer: Vec::new(),
            slots: Vec::new(),
            tail: None,
            ranks: BTreeMap::new(),
        };
        let mut tail: Option<Envelope> = None;
        let mut m_axes = [RecordAxis::default(); MOpcode::ALL.len()];
        let jobs = self
            .0
            .iter()
            .map(|(&trace, axes)| {
                let occupied = axes.map(|axis| axis.values().flatten().next().is_some());
                ((trace, *axes, auxiliary.to_vec()), occupied)
            })
            .collect::<Vec<_>>();
        let pending = jobs
            .par_iter()
            .filter(|(key, occupied)| {
                (!auxiliary.is_empty() || occupied.contains(&true)) && !traces.contains_key(key)
            })
            .map(|(key, occupied)| {
                sparse_trace(key, *occupied)
                    .map(|result| (key.clone(), result))
                    .map_err(|error| error.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        traces.extend(pending);
        for (key, occupied) in jobs {
            let (trace, axes, _) = key;
            let has_m = occupied.contains(&true);
            if !has_m && auxiliary.is_empty() {
                let _ = records.ranks.insert(trace, BTreeMap::from([(None, 0)]));
                enclose(&mut tail, Envelope::of(&[]));
                continue;
            }
            let ([outer, slots], ranks) = traces.get(&key).ok_or("missing sparse trace")?.clone();
            let key = json!({"log_trace": trace});
            let rule = json!({"kind": "bound", "argument": "B2_sparse_geometry_and_hosted_outer"});
            let outer = outer.record(
                "spartan.outer",
                &["SparsePrologue", "F2", "BatchMixing", "Rounds", "Endpoints"],
                key.clone(),
                rule.clone(),
            );
            records.outer.push(outer);
            let _ = records.ranks.insert(trace, ranks.clone());
            if !has_m {
                enclose(&mut tail, Envelope::of(&[]));
                continue;
            }
            let pointer = m_pointer_ceiling(trace)?;
            for (axis, next) in m_axes.iter_mut().zip(axes) {
                axis.include(next);
            }
            for rank in ranks.into_keys() {
                if let Some(rank) = rank {
                    let [_, _, phase] = m_bridge_schedules(occupied, rank, &pointer)?;
                    enclose(&mut tail, Envelope::of(&[phase]));
                } else {
                    enclose(&mut tail, Envelope::of(&[]));
                }
            }
            let mut slots = slots.record(
                "router.slots",
                &["Membership", "Gather", "PrefixCoefficients"],
                key,
                rule,
            );
            slots["axes"] = json!(axes.map(RecordAxis::describe));
            records.slots.push(slots);
        }
        if let Some(tail) = tail.filter(|_| !records.slots.is_empty()) {
            let mut record = tail.record(
                "router.cycles.after",
                &["PointerCertificate", "ColumnReadCoefficients"],
                json!({}),
                json!({"kind": "bound", "argument": "occupied_M_sources_and_pointer_digit_ceiling"}),
            );
            record["axes"] = json!(m_axes.map(RecordAxis::describe));
            records.tail = Some(record);
        }
        Ok(records)
    }
}

fn sparse_trace(
    (trace, axes, auxiliary): &SparseTraceKey,
    occupied: [bool; MOpcode::ALL.len()],
) -> Result<SparseTrace, Box<dyn Error>> {
    let heights = axes.map(|axis| axis.values().collect::<Vec<_>>());
    let bridge = if occupied.contains(&true) {
        Some(m_bridge_schedules(
            occupied,
            0,
            &m_pointer_ceiling(*trace)?,
        )?)
    } else {
        None
    };
    let mut outer = None;
    let mut slots = None;
    let mut prices = HashSet::new();
    let (peak, ranks) = visit_sparse_domain(&heights, *trace, auxiliary, |batch, phases| {
        if batch == RoundBatch::Outer {
            // Different claim counts can leave every grind and loss unchanged.
            // The duplex inventory still needs every realization.
            let key = phases.iter().map(|p| (p.bits, p.loss)).collect::<Vec<_>>();
            if prices.insert(key) {
                enclose(&mut outer, Envelope::of(phases));
            } else if let Some(bound) = &mut outer {
                bound.include_inventory(phases);
            }
        } else if let ([membership], Some([gather, prefix, _])) = (phases, bridge) {
            enclose(&mut slots, Envelope::of(&[*membership, gather, prefix]));
        } else {
            enclose(&mut slots, Envelope::of(phases));
        }
    })?;
    super::profile(format_args!(
        "sparse trace {trace}: {peak} peak Outer states, {} distinct prices",
        prices.len()
    ));
    Ok((
        [
            outer.ok_or("empty sparse record domain")?,
            slots.ok_or("empty M membership domain")?,
        ],
        ranks,
    ))
}

fn enclose(bound: &mut Option<Envelope>, next: Envelope) {
    if let Some(bound) = bound {
        bound.enclose(&next);
    } else {
        *bound = Some(next);
    }
}

pub(super) fn bigint_bridge(axes: &Axes) -> Result<[Value; 2], Box<dyn Error>> {
    let mut gather = Envelope::of(&[]);
    let mut close = Envelope::of(&[]);
    for (trace, records) in axes.traces() {
        let classes = records.bigint.ok_or("missing bigint axes")?;
        let heights = classes
            .into_iter()
            .map(|axis| axis.values().flatten().last());
        let [front, tail] = bigint_bridge_ceiling(trace, heights)?;
        gather.enclose(&Envelope::of(&front));
        close.enclose(&phase_interval(&[], &tail)?);
    }
    let rule = json!({"kind":"bound", "argument":"lane_and_port_class_maxima"});
    Ok([
        gather.record(
            "bitz.bigint.gather",
            &["BigintGather"],
            json!({}),
            rule.clone(),
        ),
        close.record("router.cycles.after", &["BigintRecord"], json!({}), rule),
    ])
}

#[derive(Default)]
pub(super) struct Forests {
    records: BTreeMap<bool, ForestRecords>,
    chains: BTreeMap<bool, Vec<Levels>>,
}

#[derive(Clone)]
pub(super) struct ForestRecords {
    pub(super) records: [Value; 2],
    pub(super) auxiliary: Vec<(usize, usize)>,
}

impl Forests {
    pub(super) fn records(
        &mut self,
        xbigint: bool,
        whir: &mut WhirRecords<'_>,
    ) -> Result<ForestRecords, Box<dyn Error>> {
        let records = match self.records.entry(xbigint) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let version = if xbigint {
                    BitzVersion::XBIGINT
                } else {
                    BitzVersion::DEFAULT
                };
                let levels = domain_level_chains(&version)?;
                let records = project(&version, &levels, whir)?;
                let mut compact = BTreeMap::new();
                for levels in levels {
                    let _ = compact.entry(exponent_geometry(&levels)).or_insert(levels);
                }
                let _ = self.chains.insert(xbigint, compact.into_values().collect());
                entry.insert(records)
            }
        };
        Ok(records.clone())
    }

    pub(super) fn chains(&self, xbigint: bool) -> Result<&[Levels], Box<dyn Error>> {
        self.chains
            .get(&xbigint)
            .map(Vec::as_slice)
            .ok_or_else(|| "missing BitZ domain chains".into())
    }
}

fn project(
    version: &BitzVersion,
    levels: &[Levels],
    whir: &mut WhirRecords<'_>,
) -> Result<ForestRecords, Box<dyn Error>> {
    let mut auxiliary = BTreeSet::new();
    let mut terminal = BTreeSet::new();
    for levels in levels {
        let root = AuxRoot::planned(levels, version)?;
        if let Some(source) = AuxSource::new(levels, root.as_ref())? {
            let tables = source.layout().tables().len();
            let _ = auxiliary.insert((source.variables(), tables));
            let _ =
                terminal.insert(whir.single_record(source.geometry(), source.parameters(), "a")?);
        }
    }

    let record = |boundary| {
        json!({
            "boundary": boundary, "whir_refs": terminal, "allow_absent": true,
        })
    };
    let mut commit = record("commit.auxiliary");
    commit["absorbed_blocks"] = json!(0);
    Ok(ForestRecords {
        records: [commit, record("open.auxiliary")],
        auxiliary: auxiliary.into_iter().collect(),
    })
}
