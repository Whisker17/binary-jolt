use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    error::Error,
    time::Instant,
};

use binary_jolt_arith::{Configuration, FamilyKind, Layout, MAX_CHUNKS};
use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor,
    bitz::plan::BIGINT_CLASSES,
    continuation::Role,
    key::FamilyEntry,
    stages::memory::read::RamPortFields,
    statement::FamilyDescriptor,
    test_utils::grind_audit::{
        projection::{
            read_ceiling, BytecodeHull, DomainSlice, FixedMemory, MemoryClass, RetainedMemory,
        },
        BinaryPhase,
    },
};
use rayon::prelude::*;
use serde_json::Value;

use super::{
    binary::{phase_interval, Axes, RecordAxis, TraceAxes},
    joint::JointCache,
    profile,
    whir::exponents,
    Envelope,
};

#[derive(Default)]
pub(super) struct Records {
    hulls: BTreeMap<usize, TraceHulls>,
    traces: BTreeMap<Key, [String; 2]>,
}

#[derive(Default)]
struct TraceHulls {
    binary: BTreeMap<(usize, RecordAxis), BytecodeHull>,
    ports: BTreeMap<(u64, bool, usize, RecordAxis), BytecodeHull>,
    classes: BTreeMap<(u64, BTreeSet<DomainSlice>), BytecodeHull>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    configuration: u16,
    output: bool,
    committed: bool,
    trace: usize,
    bytecode_mask: u64,
    ram_mask: u64,
    records: TraceAxes,
    rank: Option<usize>,
    domains: BTreeSet<DomainSlice>,
}

impl Records {
    pub(super) fn segments(
        &mut self,
        joint: &mut JointCache,
        (role, committed): (Role, bool),
        configuration: Configuration,
        (bytecode_mask, ram_mask): (u64, u64),
        refs: &[String],
        (axes, ranks, rows): (
            &Axes,
            &BTreeMap<usize, RecordAxis>,
            &[RegistrationDescriptor],
        ),
    ) -> Result<[Value; 2], Box<dyn Error>> {
        let mut reads = Vec::new();
        let mut bytecodes = Vec::new();
        let mut pending = BTreeMap::new();
        for (trace, records) in axes.traces() {
            let domains = rows
                .iter()
                .filter(|row| {
                    (role == Role::Single || row.permits_chunk_roles())
                        && row.fields().sizes.trace_bits & (1 << trace) != 0
                })
                .map(|row| row.registration_hull(trace as u8))
                .collect::<Result<_, _>>()?;
            let key = Key {
                configuration: configuration.mask(),
                output: role.has_output(),
                committed,
                trace,
                bytecode_mask,
                ram_mask,
                records,
                domains,
                rank: ranks
                    .get(&trace)
                    .and_then(|axis| axis.values().flatten().last()),
            };
            let _ = self.hulls.entry(trace).or_default();
            let _ = pending.insert(trace, key);
        }
        // Caches are disjoint across trace exponents. Intern the results in
        // trace order because the wire-independent ledger numbers nodes by visit.
        let jobs = self
            .hulls
            .iter_mut()
            .filter_map(|(trace, hulls)| {
                let key = pending.get(trace)?;
                (!self.traces.contains_key(key)).then_some((hulls, key))
            })
            .collect::<Vec<_>>();
        let projected = jobs
            .into_par_iter()
            .map(|(hulls, key)| {
                hulls
                    .project(key, configuration, role)
                    .map(|branches| (key, branches))
                    .map_err(|error| error.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (key, [codes, reads]) in projected {
            let branches = codes
                .into_iter()
                .map(|(n, bound)| Ok((n, joint.bytecode_leaf(bound)?)))
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            let bytecode = joint.select("log_bytecode", branches)?;
            let branches = reads
                .into_iter()
                .map(|(n, read)| Ok((n, joint.bound_leaf(read.bound_record())?)))
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            let read = joint.select("log_ram", branches)?;
            let _ = self.traces.insert(key.clone(), [read, bytecode]);
        }
        for (trace, key) in pending {
            let [read, bytecode] = self.traces.get(&key).ok_or("missing memory selector")?;
            reads.push((trace, read.clone()));
            bytecodes.push((trace, bytecode.clone()));
        }
        let read = joint.select("log_trace", reads)?;
        let bytecode = joint.select("log_trace", bytecodes)?;
        Ok([
            joint.segment("memory.read", &["log_trace", "log_ram"], refs, read)?,
            joint.segment(
                "memory.bytecode",
                &["log_trace", "log_bytecode"],
                refs,
                bytecode,
            )?,
        ])
    }
}

type Branches = Vec<(usize, Envelope)>;

impl TraceHulls {
    fn project(
        &mut self,
        key: &Key,
        configuration: Configuration,
        role: Role,
    ) -> Result<[Branches; 2], Box<dyn Error>> {
        let start = Instant::now();
        let hull = self.compile(key, configuration)?;
        let mut memory = FixedMemory::new(key.trace, role, key.committed);
        let mut codes = Vec::new();
        for bytecode in exponents(key.bytecode_mask) {
            let layout = Layout::new_with_configuration(
                bytecode,
                configuration.min_log_ram(),
                0,
                configuration,
            )?;
            codes.push((bytecode, bytecode_bound(&hull, &mut memory, &layout)?));
        }
        let mut reads = Vec::new();
        for ram in exponents(key.ram_mask) {
            let layout = Layout::new_with_configuration(1, ram, 0, configuration)?;
            reads.push((ram, read_bound(&layout, role, key.records)?));
        }
        profile(format_args!(
            "memory config {} trace {}: {} round positions, {} peak degrees in {:.3}s",
            configuration.mask(),
            key.trace,
            hull.degrees.len(),
            hull.degrees
                .iter()
                .map(BTreeSet::len)
                .max()
                .unwrap_or_default(),
            start.elapsed().as_secs_f64()
        ));
        Ok([codes, reads])
    }

    fn compile(
        &mut self,
        key: &Key,
        configuration: Configuration,
    ) -> Result<BytecodeHull, Box<dyn Error>> {
        let trace = key.trace;
        let mut hull = BytecodeHull::default();
        let bytecode = 1;
        let mut splits = BTreeMap::new();
        for ram in exponents(key.ram_mask) {
            let base = Layout::new_with_configuration(bytecode, ram, 0, configuration)?;
            for layout in layouts(&base) {
                let widths = layout
                    .ram_ra()
                    .iter()
                    .map(|chunk| chunk.bits())
                    .collect::<Vec<_>>();
                let _ = splits.insert(widths, layout);
            }
        }
        let layout = splits.values().next().ok_or("empty RAM mask")?;
        for (i, axis) in key.records.binary.into_iter().enumerate() {
            let kind = if i == 0 {
                FamilyKind::GfMultiply
            } else {
                FamilyKind::CarrylessMultiply
            };
            let cached = match self.binary.entry((i, axis)) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(BytecodeHull::binary(
                    trace,
                    layout,
                    kind,
                    axis.values().flatten(),
                )?),
            };
            hull.append(cached);
        }
        for (keccak, axes) in [(true, key.records.keccak), (false, key.records.straddle)] {
            let Some(axes) = axes else { continue };
            for (slot, axis) in axes.into_iter().enumerate() {
                let cached = match self.ports.entry((key.ram_mask, keccak, slot, axis)) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        let mut bound = BytecodeHull::default();
                        for height in axis.values().flatten() {
                            let mut slots = [None; 2];
                            slots[slot] = Some(height);
                            let (k, s) = if keccak {
                                (slots, [None; 2])
                            } else {
                                ([None; 2], slots)
                            };
                            for layout in splits.values() {
                                bound.retained(
                                    &RetainedMemory::new(trace, layout, k, s, &[])?,
                                    layout,
                                )?;
                            }
                        }
                        entry.insert(bound)
                    }
                };
                hull.append(cached);
            }
        }
        if configuration.xbigint() {
            let cached = match self.classes.entry((key.ram_mask, key.domains.clone())) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let families = FamilyEntry::of(configuration);
                    let vacant = vec![0; FamilyEntry::exponent_entries(&families).count()];
                    let mut axes: [BytecodeHull; BIGINT_CLASSES] = Default::default();
                    for layout in splits.values() {
                        let descriptor = FamilyDescriptor::new(layout, trace, &families, &vacant)?;
                        let fields = RamPortFields {
                            read_writers: 1,
                            ..Default::default()
                        };
                        for domain in &key.domains {
                            let classes =
                                MemoryClass::for_domain(&descriptor, domain, Some(fields))?;
                            BytecodeHull::classes(&mut axes, &classes);
                        }
                    }
                    let mut classes = BytecodeHull::default();
                    for axis in axes {
                        classes.append(&axis);
                    }
                    entry.insert(classes)
                }
            };
            hull.append(cached);
        }
        if let Some(rank) = key.rank {
            hull.integer(trace, rank)?;
        }
        Ok(hull)
    }
}

fn read_bound(layout: &Layout, role: Role, axes: TraceAxes) -> Result<Envelope, Box<dyn Error>> {
    let max = |axis: RecordAxis| axis.values().flatten().last();
    let events = read_ceiling(
        layout,
        role,
        axes.keccak.unwrap_or_default().map(max),
        axes.straddle.unwrap_or_default().map(max),
        axes.bigint.unwrap_or_default().map(max),
    )?;
    let mut bound = Envelope::of(&[]);
    for event in events {
        let price = event.price.ok_or("unpriced Read phase")?;
        let high = BinaryPhase {
            loss: price.loss,
            bits: price.checked_bits,
            absorbed_blocks: event.inventory.absorbed_blocks,
            squeezed_blocks: event.inventory.squeezed_blocks,
        };
        bound = bound.then(&phase_interval(&[], &[high])?);
    }
    Ok(bound)
}

fn bytecode_bound(
    hull: &BytecodeHull,
    memory: &mut FixedMemory,
    layout: &Layout,
) -> Result<Envelope, Box<dyn Error>> {
    let (prefix, product_prices, parameters, mixing, widths) = hull.framing(memory, layout)?;
    // Both binary families can occur. Their alternative grind difficulties and
    // the optional phases in the prefix must each include the absent case.
    // An optional nonce cannot filter errors from earlier phases.
    let mut bound = Envelope::of(&[]);
    for phase in prefix.into_iter().chain(product_prices.iter().copied()) {
        let mut event = Envelope::of(&[phase]);
        event.enclose(&Envelope::of(&[]));
        bound = bound.then(&event);
    }
    if let Some(parameters) = parameters {
        bound = bound.then(&phase_interval(&[], &[parameters])?);
    }
    bound = bound.then(&Envelope::of(&[mixing]));
    // Optional High-aligned extensions can precede the native rounds, never
    // remove one. Every candidate uses its own nonce before we take extrema.
    for offset in (0..widths.len().max(hull.degrees.len())).rev() {
        let native = widths
            .len()
            .checked_sub(offset + 1)
            .map_or(0, |index| widths[index]);
        let mut round = if native == 0 {
            Envelope::of(&[])
        } else {
            Envelope::of(&[BinaryPhase::round(native)?])
        };
        if let Some(degrees) = hull.degrees.get(offset) {
            for &degree in degrees.range((native + 1)..) {
                round.enclose(&Envelope::of(&[BinaryPhase::round(degree)?]));
            }
        }
        bound = bound.then(&round);
    }
    Ok(bound)
}

// The address-phase batch reads the bytecode exponent. The class lowering
// reads the RAM split, so one valid bytecode split suffices per RAM split.
fn layouts(base: &Layout) -> impl Iterator<Item = Layout> + '_ {
    let ram = base.log_K_ram();
    std::iter::once(base.clone()).chain((1..=MAX_CHUNKS.min(ram)).filter_map(move |split| {
        if split == base.ram_ra().len() {
            return None;
        }
        base.with_read_address_counts(1, split).ok()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compose::Bound, exact::Dyadic};
    use binary_jolt_arith::{integer::MOpcode, Addon};
    use binary_jolt_verifier::test_utils::grind_audit::projection::PricedEvent;

    // keep: (c) the round hull covers placed mixtures including the empty and scalar branches
    #[test]
    fn mixed_bytecode_encloses_placed_schedules() -> Result<(), Box<dyn Error>> {
        let configuration = Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Xkeccak)
            .with(Addon::Xgf128)
            .with(Addon::Zbc)
            .with(Addon::Zicclsm);
        let layout = Layout::new_with_configuration(5, 11, 0, configuration)?;
        let families = FamilyEntry::of(configuration);
        let trace = 12;
        let mut memory = FixedMemory::new(trace, Role::First, true);
        let mut records = TraceHulls::default();
        let axis = RecordAxis::from_values([None, Some(0), Some(1), Some(2)]);
        let keccak = RecordAxis::from_values([None, Some(9), Some(10)]);
        let axes = TraceAxes {
            binary: [axis; 2],
            keccak: Some([keccak; 2]),
            straddle: Some([axis; 2]),
            bigint: None,
        };
        let key = Key {
            configuration: configuration.mask(),
            output: false,
            committed: true,
            trace,
            bytecode_mask: 1 << 5,
            ram_mask: 1 << 11,
            records: axes,
            rank: Some(1),
            domains: BTreeSet::new(),
        };
        let hull = records.compile(&key, configuration)?;
        let read = read_bound(&layout, Role::First, axes)?;
        let host = bytecode_bound(&hull, &mut memory, &layout)?;
        let mut runs: [Vec<PricedEvent>; 2] = Default::default();
        for occupied in [false, true] {
            let exponents = FamilyEntry::exponent_slots(&families)
                .map(|(entry, slot)| {
                    if !occupied || entry.kind == FamilyKind::IntegerM.code() {
                        0
                    } else if entry.kind == FamilyKind::Keccak.code() {
                        10 + slot as u8
                    } else {
                        entry.n_min() + 1
                    }
                })
                .collect::<Vec<_>>();
            let base = FamilyDescriptor::new(&layout, trace, &families, &exponents)?;
            for count in 0..=2 {
                let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { count } else { 0 });
                memory.visit(&base.clone().with_integer_counts(&counts)?, &mut runs)?;
                for (envelope, events) in [&read, &host].into_iter().zip(&runs) {
                    let prices = events
                        .iter()
                        .filter_map(|event| Some((event.price?, event.executions)))
                        .flat_map(|(price, n)| {
                            std::iter::repeat_n((price.checked_bits, Dyadic::units(price.loss)), n)
                        });
                    let bound = Bound::of_iter(prices);
                    assert!(envelope.bound.eta >= bound.eta && envelope.bound.fv >= bound.fv);
                    assert!(envelope.bound.bits <= bound.bits);
                    assert!(
                        envelope.absorbed
                            >= events
                                .iter()
                                .map(|e| e.inventory.absorbed_blocks)
                                .sum::<usize>()
                    );
                    assert!(
                        envelope.squeezed
                            >= events
                                .iter()
                                .map(|e| e.inventory.squeezed_blocks)
                                .sum::<usize>()
                    );
                    assert!(events
                        .iter()
                        .all(|e| e.inventory.max_phase_blocks <= envelope.longest));
                }
            }
        }
        Ok(())
    }
}
