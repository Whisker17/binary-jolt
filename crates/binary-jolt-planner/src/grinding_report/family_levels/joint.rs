use std::collections::{btree_map::Entry, BTreeMap};
use std::error::Error;

use binary_jolt_verifier::admission::descriptor::RegistrationDescriptor;
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::test_utils::grind_audit::projection::{
    project_joint, DomainSlice, EventInventory, PricedEvent, ProjectionSink, ProjectionStats,
    StateId, Window,
};

use serde_json::{json, Value};

use super::reader::{span_entries, DOMAIN_RULE, REGISTRATION_SPAN, RULE};
use super::{profile, Envelope, BOUND_PRECISION, PLACEMENT_RULE_VERSION};
use crate::compose::Bound;
use crate::exact::{bits_for, Dyadic};

#[derive(Clone)]
pub(super) struct JointBound {
    price: Bound,
    inventory: EventInventory,
    shortfall: u32,
}

impl JointBound {
    fn identity() -> Self {
        Self {
            price: Bound::of(&[]),
            inventory: EventInventory::default(),
            shortfall: 0,
        }
    }

    pub(super) fn of(events: &[PricedEvent]) -> Result<Self, Box<dyn Error>> {
        let mut bound = Self::identity();
        for event in events {
            bound.inventory = sequential(bound.inventory, event.inventory)?;
            let Some(price) = &event.price else {
                continue;
            };
            let error = Dyadic::units(price.loss);
            let bits = price.checked_bits;
            if !error.is_zero() {
                bound.shortfall = bound.shortfall.max(bits_for(&error).saturating_sub(bits));
            }
            bound.price = bound
                .price
                .then(&Bound::repeated(bits, error, event.executions));
        }
        Ok(bound)
    }

    fn then(&self, next: &Self) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            price: self.price.then(&next.price),
            inventory: sequential(self.inventory, next.inventory)?,
            shortfall: self.shortfall.max(next.shortfall),
        })
    }

    pub(super) fn enclose(&mut self, next: &Self) {
        self.price.enclose(&next.price);
        self.inventory.absorbed_blocks = self
            .inventory
            .absorbed_blocks
            .max(next.inventory.absorbed_blocks);
        self.inventory.squeezed_blocks = self
            .inventory
            .squeezed_blocks
            .max(next.inventory.squeezed_blocks);
        self.inventory.max_phase_blocks = self
            .inventory
            .max_phase_blocks
            .max(next.inventory.max_phase_blocks);
        self.inventory.other_queries = self
            .inventory
            .other_queries
            .max(next.inventory.other_queries);
        self.shortfall = self.shortfall.max(next.shortfall);
    }

    pub(super) fn record(&self) -> Value {
        let ceil = |r: &Dyadic| r.ceil_scaled(BOUND_PRECISION).to_string();
        json!({
            "eta_max": ceil(&self.price.eta),
            "fv_max": ceil(&self.price.fv),
            "bits_min": self.price.bits,
            "shortfall_max": self.shortfall,
            "absorbed_blocks": self.inventory.absorbed_blocks,
            "squeezed_blocks": self.inventory.squeezed_blocks,
            "max_phase_blocks": self.inventory.max_phase_blocks,
            "other_queries": self.inventory.other_queries,
        })
    }
}

fn sequential(a: EventInventory, b: EventInventory) -> Result<EventInventory, Box<dyn Error>> {
    let add = |a: usize, b| a.checked_add(b).ok_or("joint inventory overflow");
    Ok(EventInventory {
        absorbed_blocks: add(a.absorbed_blocks, b.absorbed_blocks)?,
        squeezed_blocks: add(a.squeezed_blocks, b.squeezed_blocks)?,
        max_phase_blocks: a.max_phase_blocks.max(b.max_phase_blocks),
        other_queries: add(a.other_queries, b.other_queries)?,
    })
}

#[derive(Default)]
struct Reducer {
    states: BTreeMap<StateId, JointBound>,
    bound: Option<JointBound>,
    error: Option<Box<dyn Error>>,
}

impl Reducer {
    fn transfer(&self, from: StateId, run: &[PricedEvent]) -> Result<JointBound, Box<dyn Error>> {
        let run = JointBound::of(run)?;
        if from == StateId(0) {
            Ok(run)
        } else {
            self.states
                .get(&from)
                .ok_or("unknown predecessor state")?
                .then(&run)
        }
    }

    fn finish_path(&mut self, bound: Result<JointBound, Box<dyn Error>>) {
        match bound {
            Ok(next) => {
                if let Some(bound) = &mut self.bound {
                    bound.enclose(&next);
                } else {
                    self.bound = Some(next);
                }
            }
            Err(error) => self.error = Some(error),
        }
    }

    fn memory_path(&mut self, run: &[PricedEvent], tail: EventInventory) {
        if self.error.is_none() {
            self.finish_path(JointBound::of(run).and_then(|mut bound| {
                bound.inventory = sequential(bound.inventory, tail)?;
                Ok(bound)
            }));
        }
    }

    fn finish(self) -> Result<JointBound, Box<dyn Error>> {
        if let Some(error) = self.error {
            return Err(error);
        }
        self.bound
            .ok_or_else(|| "joint domain has no accepting path".into())
    }
}

impl ProjectionSink for Reducer {
    fn edge(&mut self, from: StateId, to: StateId, run: &[PricedEvent]) {
        if self.error.is_some() {
            return;
        }
        match self.transfer(from, run) {
            Ok(next) => {
                let _ = self
                    .states
                    .entry(to)
                    .and_modify(|bound| bound.enclose(&next))
                    .or_insert(next);
            }
            Err(error) => self.error = Some(error),
        }
    }

    fn accept(&mut self, end: StateId) {
        let root = (end == StateId(0)).then(JointBound::identity);
        let next = root.as_ref().or_else(|| self.states.get(&end));
        let Some(next) = next else {
            if self.error.is_none() {
                self.error = Some("missing accepting state".into());
            }
            return;
        };
        if let Some(bound) = &mut self.bound {
            bound.enclose(next);
        } else {
            self.bound = Some(next.clone());
        }
    }

    fn terminal(&mut self, from: StateId, _end: StateId, run: &[PricedEvent]) {
        if self.error.is_some() {
            return;
        }
        self.finish_path(self.transfer(from, run));
    }
}

#[derive(Default)]
pub(super) struct JointCache {
    registration_records: BTreeMap<Vec<String>, Value>,
    registration_bounds: BTreeMap<DomainSlice, (JointBound, ProjectionStats)>,
    bounds: Vec<Value>,
    bounds_by_value: BTreeMap<Vec<u8>, u32>,
    domains: BTreeMap<String, Value>,
    domains_by_value: BTreeMap<Vec<u8>, String>,
    nodes: BTreeMap<String, Value>,
    nodes_by_value: BTreeMap<Vec<u8>, String>,
    bytecode_padding: [usize; 3],
}

pub(super) const BYTECODE_INVENTORY_MULTIPLE: usize = 32;

type RegistrationProfile = Vec<(usize, ProjectionStats)>;

fn reduce_window(
    domain: &DomainSlice,
    window: Window<'_>,
) -> Result<(JointBound, ProjectionStats), Box<dyn Error>> {
    let mut sink = Reducer::default();
    let stats = match window {
        Window::Memory(memory, classes) => {
            memory.project_envelope(domain, classes, |run, tail| sink.memory_path(run, tail))?
        }
        _ => project_joint(domain, window, &mut sink)?,
    };
    Ok((sink.finish()?, stats))
}

pub(super) fn joint_records(
    rows: &[RegistrationDescriptor],
    role: Role,
    cache: &mut JointCache,
) -> Result<Option<Value>, Box<dyn Error>> {
    let rows = rows
        .iter()
        .filter(|row| role == Role::Single || row.permits_chunk_roles())
        .collect::<Vec<_>>();
    if rows.is_empty() {
        return Ok(None);
    }
    let digests = rows
        .iter()
        .map(|row| super::hex(&row.digest().0))
        .collect::<Vec<_>>();
    if let Some(record) = cache.registration_records.get(&digests) {
        return Ok(Some(record.clone()));
    }
    let traces = rows
        .into_iter()
        .flat_map(|row| {
            super::exponents(row.fields().sizes.trace_bits)
                .map(move |trace| Ok((trace, row.registration_hull(u8::try_from(trace)?)?)))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let (record, _) = cache.registration_record(&digests, traces)?;
    let _ = cache.registration_records.insert(digests, record.clone());
    Ok(Some(record))
}

impl JointCache {
    pub(super) fn registration_record(
        &mut self,
        descriptor_refs: &[String],
        traces: impl IntoIterator<Item = (usize, DomainSlice)>,
    ) -> Result<(Value, RegistrationProfile), Box<dyn Error>> {
        let mut stats = Vec::new();
        let mut bounds = BTreeMap::new();
        for (trace, domain) in traces {
            // The same registration hull recurs under distinct hash-suite digests.
            let (bound, projection) = match self.registration_bounds.entry(domain) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let result = reduce_window(entry.key(), Window::BigintRegistration)?;
                    entry.insert(result)
                }
            };
            let _ = bounds
                .entry(trace)
                .and_modify(|current: &mut JointBound| current.enclose(bound))
                .or_insert_with(|| bound.clone());
            stats.push((trace, projection.clone()));
        }
        let children = bounds
            .into_iter()
            .map(|(trace, bound)| Ok((trace, self.bound_leaf(bound.record())?)))
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
        let root = self.select("log_trace", children)?;
        let record = self.segment(REGISTRATION_SPAN, &["log_trace"], descriptor_refs, root)?;
        Ok((record, stats))
    }

    pub(super) fn select(
        &mut self,
        axis: &str,
        children: impl IntoIterator<Item = (usize, String)>,
    ) -> Result<String, Box<dyn Error>> {
        let mut runs = Vec::<(usize, usize, String)>::new();
        for (coordinate, leaf) in children {
            if let Some((_, hi, child)) = runs.last_mut() {
                if coordinate <= *hi {
                    return Err("unordered or duplicate skeleton coordinate".into());
                }
                if *hi + 1 == coordinate && *child == leaf {
                    *hi = coordinate;
                    continue;
                }
            }
            runs.push((coordinate, coordinate, leaf));
        }
        let (_, _, first) = runs.first().ok_or("empty skeleton domain")?;
        if runs.iter().all(|(_, _, id)| id == first) {
            Ok(first.clone())
        } else {
            self.node(json!({"kind": "select", "axis": axis, "runs": runs}))
        }
    }

    pub(super) fn segment(
        &mut self,
        boundary: &str,
        axes: &[&str],
        descriptor_refs: &[String],
        root: String,
    ) -> Result<Value, Box<dyn Error>> {
        let mut refs = descriptor_refs.to_vec();
        refs.sort_unstable();
        let mut domain = json!({
            "axes": axes,
            "descriptor_refs": refs,
            "coverage": "cell_product",
            "placement_rule_version": PLACEMENT_RULE_VERSION,
            "rule": DOMAIN_RULE,
        });
        if boundary == "memory.bytecode" {
            domain["inventory_block_multiple"] = json!(BYTECODE_INVENTORY_MULTIPLE);
        }
        let axes_ref = intern("jd", domain, &mut self.domains, &mut self.domains_by_value)?;
        let entries = span_entries(boundary).ok_or("unknown joint boundary")?;
        Ok(json!({
            "boundary": boundary,
            "entries": entries,
            "rule": RULE,
            "axes_ref": axes_ref,
            "port_refs": [root],
        }))
    }

    pub(super) fn bound_leaf(&mut self, value: Value) -> Result<String, Box<dyn Error>> {
        let key = serde_json::to_vec(&value)?;
        let bound_ref = *self
            .bounds_by_value
            .entry(key)
            .or_insert(u32::try_from(self.bounds.len())?);
        if bound_ref as usize == self.bounds.len() {
            self.bounds.push(value);
        }
        self.node(json!({"kind": "bound", "bound_ref": bound_ref}))
    }

    pub(super) fn bytecode_leaf(&mut self, mut bound: Envelope) -> Result<String, Box<dyn Error>> {
        for (blocks, padding) in [&mut bound.absorbed, &mut bound.squeezed, &mut bound.longest]
            .into_iter()
            .zip(&mut self.bytecode_padding)
        {
            let rounded = blocks
                .checked_next_multiple_of(BYTECODE_INVENTORY_MULTIPLE)
                .ok_or("Bytecode inventory ceiling overflow")?;
            *padding = (*padding).max(rounded - *blocks);
            *blocks = rounded;
        }
        self.bound_leaf(bound.bound_record())
    }

    fn node(&mut self, value: Value) -> Result<String, Box<dyn Error>> {
        intern("j", value, &mut self.nodes, &mut self.nodes_by_value)
    }

    pub(super) fn finish(self) -> (Vec<Value>, BTreeMap<String, Value>, BTreeMap<String, Value>) {
        profile(format_args!(
            "Bytecode inventory padding (absorbed, squeezed, longest): {:?} blocks",
            self.bytecode_padding,
        ));
        (self.bounds, self.domains, self.nodes)
    }
}

fn intern(
    prefix: &str,
    value: Value,
    values: &mut BTreeMap<String, Value>,
    ids: &mut BTreeMap<Vec<u8>, String>,
) -> Result<String, Box<dyn Error>> {
    let key = serde_json::to_vec(&value)?;
    Ok(ids
        .entry(key)
        .or_insert_with(|| {
            let id = format!("{prefix}/{}", values.len());
            let _ = values.insert(id.clone(), value);
            id
        })
        .clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::{integer::MOpcode, FamilyKind, Layout};
    use binary_jolt_verifier::{
        admission::{
            descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP, Admission, DescriptorPolicy,
        },
        key::{FamilyEntry, ProgramKey},
        preprocessing::VerifierPreprocessing,
        statement::FamilyDescriptor,
        whir::WhirBits,
    };
    use num::BigRational;

    // keep: (c) Bytecode inventory ceilings share bounds while preserving exact prices
    #[test]
    fn bytecode_inventory_ceiling() -> Result<(), Box<dyn Error>> {
        let bound = Envelope {
            bound: Bound::of(&[(3, Dyadic::units(8u32))]),
            absorbed: 33,
            squeezed: 31,
            longest: 30,
        };
        let mut expected = bound.bound_record();
        expected["absorbed_blocks"] = json!(64);
        expected["squeezed_blocks"] = json!(32);
        expected["max_phase_blocks"] = json!(32);
        let mut cache = JointCache::default();
        let adjacent = Envelope {
            absorbed: 34,
            ..bound.clone()
        };
        assert_eq!(cache.bytecode_leaf(bound)?, cache.bytecode_leaf(adjacent)?);
        assert_eq!(cache.bytecode_padding, [31, 1, 2]);
        assert_eq!(cache.finish().0, [expected]);
        Ok(())
    }

    // keep: (c) both prices retain their own nonce across an interior crossing and the native suffix
    #[test]
    fn joint_price_crossing_and_required_suffix() -> Result<(), Box<dyn Error>> {
        use binary_jolt_verifier::test_utils::grind_audit::projection::{EventPrice, EventSite};
        let price = |loss, bits| {
            JointBound::of(&[PricedEvent {
                site: EventSite::Phase(None),
                tail: None,
                price: Some(EventPrice {
                    loss,
                    checked_bits: bits,
                }),
                coordinates: 1,
                executions: 1,
                inventory: EventInventory::default(),
            }])
        };
        let mut bound = price(8, 3)?;
        bound.enclose(&price(9, 4)?);
        assert_eq!(bound.price.eta.to_rational(), super::super::h2_target());
        assert_eq!(bound.price.fv.to_rational(), super::super::h2_target());
        bound.enclose(&JointBound::of(&[])?);
        let composed = bound.then(&price(2, 1)?)?;
        assert_eq!(composed.price.bits, 1);
        assert_eq!(
            composed.price.fv.to_rational(),
            super::super::h2_target() * BigRational::new(3.into(), 2.into())
        );
        for bits in [0, 3] {
            let error = Dyadic::units(1u32);
            let repeated = Bound::repeated(bits, error.clone(), 8);
            let expanded = Bound::of_iter(std::iter::repeat_n((bits, error), 8));
            assert_eq!(
                (repeated.eta, repeated.fv, repeated.bits),
                (expanded.eta, expanded.fv, expanded.bits)
            );
        }
        Ok(())
    }

    fn configuration_63(
    ) -> Result<(RegistrationDescriptor, VerifierPreprocessing<WhirBits>), Box<dyn Error>> {
        use binary_jolt_arith::{Addon, Configuration};
        use binary_jolt_verifier::admission::descriptor::rows;
        let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
        let admission = Admission::admit(
            DescriptorPolicy::with_continuations(CONTINUATION_ADVICE_CHUNK_CAP),
            &row.encode(),
        )?;
        let key = ProgramKey::<WhirBits>::from_bytes_descriptor(
            &(),
            row.digest(),
            include_bytes!(
                "../../../../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
            ),
            &admission,
        )?;
        Ok((row, VerifierPreprocessing::committed(key, (), &admission)))
    }

    // keep: (c) the configuration-63 block's capped domain projects to a compact scoped record
    #[test]
    fn configuration_63_registration_projection() -> Result<(), Box<dyn Error>> {
        let (row, preprocessing) = configuration_63()?;
        let metadata = preprocessing.program().metadata();
        let configuration = metadata.profile.configuration();
        assert_eq!(configuration.mask(), 63);
        let trace = 26;
        let layout = Layout::new_with_configuration(
            metadata.geometry.log_K_bytecode(),
            25,
            metadata.lowest_address,
            configuration,
        )?;
        let digest = super::super::hex(&row.digest().0);
        use std::io::Write as _;
        for occupied in [false, true] {
            let exponents = FamilyEntry::exponent_entries(&metadata.families)
                .map(|entry| {
                    if occupied && entry.kind == FamilyKind::GfMultiply.code() {
                        entry.n_min() + 1
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            let native = FamilyDescriptor::new(&layout, trace, &metadata.families, &exponents)?;
            let counts = MOpcode::ALL.map(|opcode| u64::from(occupied && opcode == MOpcode::MUL));
            let domain = row.registration_domain(&preprocessing, &native, Role::First, counts)?;
            let mut cache = JointCache::default();
            let (record, stats) =
                cache.registration_record(std::slice::from_ref(&digest), [(trace, domain)])?;
            let (bounds, domains, nodes) = cache.finish();
            let sizes = json!({"segment_records": [record], "joint_bounds": bounds, "joint_domains": domains, "port_records": nodes});
            let bytes = super::super::canonical(&sizes)?.len();
            let [(_, profile)] = stats.as_slice() else {
                return Err("missing profile".into());
            };
            assert!(profile.accepted > 0);
            assert!(profile.frontiers.iter().max().copied().unwrap_or(0) < 3200);
            assert_eq!(sizes["joint_bounds"][0]["shortfall_max"], 0);
            writeln!(std::io::stderr().lock(), "configuration 63, trace 26, scoped First, Xgf128 and M occupied={occupied}: {profile:?}, selector and bound tables {bytes} bytes")?;
        }
        Ok(())
    }

    // keep: (c) project the fixed-layout row and tile caps on configuration 63
    #[test]
    fn configuration_63_host_projection() -> Result<(), Box<dyn Error>> {
        use binary_jolt_verifier::{
            stages::{memory::read::RamPortFields, reduce::ports::PortSchedule},
            test_utils::grind_audit::projection::{MemoryClass, MemoryProjection},
        };
        use std::{io::Write as _, time::Instant};

        let (row, preprocessing) = configuration_63()?;
        let metadata = preprocessing.program().metadata();
        let layout = Layout::new_with_configuration(
            metadata.geometry.log_K_bytecode(),
            25,
            metadata.lowest_address,
            metadata.profile.configuration(),
        )?;
        let trace = 26;
        let exponents = vec![0; FamilyEntry::exponent_entries(&metadata.families).count()];
        let native = FamilyDescriptor::new(&layout, trace, &metadata.families, &exponents)?;
        let domain = row.registration_domain(
            &preprocessing,
            &native,
            Role::First,
            [0; MOpcode::ALL.len()],
        )?;
        let projection =
            MemoryProjection::for_placement(&native, Role::First, &PortSchedule::default(), true)?;
        let projection = projection.with_fixed_layout_ceiling(&native, &row)?;
        let start = Instant::now();
        let classes = MemoryClass::for_domain(
            &native,
            &domain,
            Some(RamPortFields {
                read_writers: 1,
                ..RamPortFields::default()
            }),
        )?;
        let window = Window::Memory(&projection, &classes);
        let mut expanded = Reducer::default();
        let stats = project_joint(&domain, window, &mut expanded)?;
        let bound = expanded.finish()?;
        let expanded_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (compact, profile) = reduce_window(&domain, window)?;
        assert_eq!(compact.price.eta, bound.price.eta);
        assert_eq!(compact.price.fv, bound.price.fv);
        assert_eq!(compact.price.bits, bound.price.bits);
        assert_eq!(compact.inventory, bound.inventory);
        assert_eq!(compact.shortfall, bound.shortfall);
        assert_eq!(bound.shortfall, 0);
        assert!(stats.accepted > 1);
        assert_eq!(profile.frontiers, stats.frontiers);
        assert!(profile.price_groups < stats.accepted);
        writeln!(std::io::stderr().lock(), "configuration 63, trace 26, scoped First, fixed Bytecode layout: {profile:?}, {} class options, {} bound bytes, {expanded_seconds:.3}s expanded, {:.3}s compact",
            classes.len(), super::super::canonical(&bound.record())?.len(), start.elapsed().as_secs_f64())?;
        Ok(())
    }
}
