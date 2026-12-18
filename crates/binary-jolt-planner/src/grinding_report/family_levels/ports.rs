use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    error::Error,
};

use binary_jolt_arith::{
    family::{capacity::RecordType, pointer::Pointer},
    Configuration, Layout,
};
use binary_jolt_verifier::{
    admission::descriptor::{minimum_cycles, RecordKey, RegistrationDescriptor, ZICCLSM_SLOT},
    bitz::bridge::records::RecordRelation,
    continuation::Role,
    test_utils::grind_audit::{
        m_pointer_ceiling, project_straddle, BinaryPhase, BytecodeBatch, ProjectedStraddle,
    },
};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::{
    binary::RecordAxis,
    joint::{JointBound, JointCache},
    whir::exponents,
    Envelope,
};

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Domain {
    heights: [RecordAxis; 2],
    bytecode_mask: u64,
}

#[derive(Default)]
pub(super) struct Axes(BTreeMap<(usize, usize), Domain>);

impl Axes {
    pub(super) fn extend(&mut self, row: &RegistrationDescriptor) {
        let fields = row.fields();
        let configuration = fields.configuration;
        if !configuration.zicclsm()
            || configuration.xkeccak()
            || configuration.xbigint()
            || configuration.xgf128()
            || configuration.zbc()
        {
            return;
        }
        for trace in exponents(fields.sizes.trace_bits) {
            for ram in exponents(fields.sizes.ram_bits) {
                let axes = self.0.entry((trace, ram)).or_default();
                axes.bytecode_mask |= fields.sizes.bytecode_bits;
                RecordAxis::extend_straddles(&mut axes.heights, row, trace);
            }
        }
    }

    pub(super) fn records(
        self,
        (role, committed): (Role, bool),
        configuration: Configuration,
        m_ranks: &BTreeMap<usize, RecordAxis>,
        descriptor_refs: &[String],
        cache: &mut Records,
        joint: &mut JointCache,
    ) -> Result<(Vec<Value>, Option<Value>), Box<dyn Error>> {
        let mut read = BTreeMap::<usize, (JointBound, [RecordAxis; 2])>::new();
        let mut suffix = BTreeMap::<usize, BTreeMap<usize, BTreeMap<usize, String>>>::new();
        let mut keys = Vec::with_capacity(self.0.len());
        let mut pending = BTreeMap::<usize, Vec<Geometry>>::new();
        for ((trace, ram), domain) in self.0 {
            let m_rank = m_ranks
                .get(&trace)
                .copied()
                .unwrap_or_else(|| RecordAxis::from_values([None]));
            let key = (
                configuration.mask(),
                trace,
                ram,
                role.has_output(),
                committed,
                domain,
                m_rank,
            );
            keys.push(key);
            if !cache.bounds.contains_key(&key) {
                pending.entry(trace).or_default().push(key);
                let _ = cache.prices.entry(trace).or_default();
            }
        }
        // Share prices across RAM sizes. Only the ordered pass assigns leaf IDs.
        let jobs = cache
            .prices
            .iter_mut()
            .filter_map(|(trace, prices)| Some((prices, pending.get(trace)?)))
            .collect::<Vec<_>>();
        let results = jobs
            .into_par_iter()
            .map(|(prices, jobs)| {
                jobs.iter()
                    .map(|&key @ (_, trace, ram, _, _, domain, rank)| {
                        bounds(
                            configuration,
                            trace,
                            ram,
                            (role, committed),
                            domain,
                            rank,
                            prices,
                        )
                        .map(|result| (key, result))
                        .map_err(|error| error.to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (key, (before_read, batches)) in results.into_iter().flatten() {
            let batches = batches
                .into_iter()
                .map(|(bytecode, batch)| Ok((bytecode, joint.bytecode_leaf(batch)?)))
                .collect::<Result<_, Box<dyn Error>>>()?;
            let _ = cache.bounds.insert(key, (before_read, batches));
        }
        for key @ (_, trace, ram, _, _, domain, _) in keys {
            let axes = domain.heights;
            let (before_read, batches) = cache.bounds.get(&key).ok_or("missing port bounds")?;
            let Some(before_read) = before_read else {
                continue;
            };
            match read.entry(ram) {
                Entry::Occupied(mut entry) => {
                    let (bound, aggregate) = entry.get_mut();
                    bound.enclose(before_read);
                    for (all, axis) in aggregate.iter_mut().zip(axes) {
                        all.include(axis);
                    }
                }
                Entry::Vacant(entry) => {
                    let _ = entry.insert((before_read.clone(), axes));
                }
            }
            for (&bytecode, leaf) in batches {
                let _ = suffix
                    .entry(trace)
                    .or_default()
                    .entry(bytecode)
                    .or_default()
                    .insert(ram, leaf.clone());
            }
        }
        let read = read
            .into_iter()
            .map(|(ram, (bound, [load, store]))| {
                let mut record = bound.record();
                record["boundary"] = json!("memory.read");
                record["entries"] = json!(["Output", "RegisterRead", "RamProtect"]);
                record["skeleton_key"] = json!({"log_ram": ram});
                record["rule"] =
                    json!({"kind": "bound", "argument": "straddle_virtual_reads_and_protection"});
                record["axes"] =
                    json!({"straddle_load": load.describe(), "straddle_store": store.describe()});
                record
            })
            .collect();
        if suffix.is_empty() {
            return Ok((read, None));
        }
        let mut traces = Vec::with_capacity(suffix.len());
        for (trace, bytecodes) in suffix {
            let bytecodes = bytecodes
                .into_iter()
                .map(|(bytecode, ram)| Ok((bytecode, joint.select("log_ram", ram)?)))
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            traces.push((trace, joint.select("log_bytecode", bytecodes)?));
        }
        let root = joint.select("log_trace", traces)?;
        let record = joint.segment(
            "memory.bytecode",
            &["log_trace", "log_bytecode", "log_ram"],
            descriptor_refs,
            root,
        )?;
        Ok((read, Some(record)))
    }
}

type Geometry = (u16, usize, usize, bool, bool, Domain, RecordAxis);
type Bounds<T> = (Option<JointBound>, BTreeMap<usize, T>);

#[derive(Default)]
pub(super) struct Records {
    bounds: BTreeMap<Geometry, Bounds<String>>,
    prices: BTreeMap<usize, BytecodeBounds>,
    pub(super) bytecode: BytecodeBounds,
}

fn bounds(
    configuration: Configuration,
    trace: usize,
    ram: usize,
    (role, committed): (Role, bool),
    domain: Domain,
    m_rank: RecordAxis,
    bytecode_bounds: &mut BytecodeBounds,
) -> Result<Bounds<Envelope>, Box<dyn Error>> {
    let [load, store] = domain.heights;
    let layout = |bytecode| Layout::new_with_configuration(bytecode, ram, 0, configuration);
    let read_layout = layout(1)?;
    let bytecode = exponents(domain.bytecode_mask)
        .map(|n| Ok((n, BytecodeBatch::new(trace, &layout(n)?, role, committed)?)))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let mut read: Option<JointBound> = None;
    let mut batches = BTreeMap::<usize, Envelope>::new();
    let choices = |axis: RecordAxis, class_id| {
        axis.values()
            .map(|height| {
                let key = RecordKey {
                    component_slot: ZICCLSM_SLOT,
                    class_id,
                };
                let cost = height.map_or(Ok(0), |height| minimum_cycles(key, height as u8, 1))?;
                Ok((height, cost))
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()
    };
    let pointer = m_pointer_ceiling(trace)?;
    let store = choices(store, RecordType::LOAD_CLASSES as u16)?;
    for (load, load_cycles) in choices(load, 0)? {
        for &(store, store_cycles) in &store {
            if load_cycles + store_cycles > 1u64 << trace {
                continue;
            }
            let ports = project_straddle(trace, &read_layout, role, [load, store])?;
            let prelude = JointBound::of(&ports.read)?;
            if let Some(bound) = &mut read {
                bound.enclose(&prelude);
            } else {
                read = Some(prelude);
            }
            for (n, batch) in &bytecode {
                let envelope = bytecode_bounds.bound(batch, Some(&ports), m_rank, &pointer)?;
                match batches.entry(*n) {
                    Entry::Occupied(mut entry) => entry.get_mut().enclose(&envelope),
                    Entry::Vacant(entry) => {
                        let _ = entry.insert(envelope);
                    }
                }
            }
        }
    }
    Ok((read, batches))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PriceKey {
    parameters: u64,
    parameter_bits: u32,
    ranks: RecordAxis,
    digits_max: usize,
}

type BytecodeKey = (u16, usize, RecordAxis, u64, bool, bool);

#[derive(Default)]
pub(super) struct BytecodeBounds {
    native_roots: BTreeMap<BytecodeKey, String>,
    widths: Vec<usize>,
    prices: BTreeMap<PriceKey, BTreeMap<Vec<usize>, [Option<Envelope>; 2]>>,
}

impl BytecodeBounds {
    pub(super) fn plain_segment(
        &mut self,
        joint: &mut JointCache,
        (role, committed): (Role, bool),
        configuration: Configuration,
        bytecode_mask: u64,
        ranks: &BTreeMap<usize, RecordAxis>,
        descriptor_refs: &[String],
    ) -> Result<Value, Box<dyn Error>> {
        let mut traces = Vec::with_capacity(ranks.len());
        for (&trace, &ranks) in ranks {
            let key = (
                configuration.mask(),
                trace,
                ranks,
                bytecode_mask,
                role.has_output(),
                committed,
            );
            let root = if let Some(root) = self.native_roots.get(&key) {
                root.clone()
            } else {
                let mut bytecodes = Vec::new();
                let pointer = m_pointer_ceiling(trace)?;
                for bytecode in exponents(bytecode_mask) {
                    let layout = Layout::new_with_configuration(
                        bytecode,
                        configuration.min_log_ram(),
                        0,
                        configuration,
                    )?;
                    let batch = BytecodeBatch::new(trace, &layout, role, committed)?;
                    let bound = self.bound(&batch, None, ranks, &pointer)?;
                    bytecodes.push((bytecode, joint.bytecode_leaf(bound)?));
                }
                let root = joint.select("log_bytecode", bytecodes)?;
                let _ = self.native_roots.insert(key, root.clone());
                root
            };
            traces.push((trace, root));
        }
        let root = joint.select("log_trace", traces)?;
        joint.segment(
            "memory.bytecode",
            &["log_trace", "log_bytecode"],
            descriptor_refs,
            root,
        )
    }

    pub(super) fn bound(
        &mut self,
        batch: &BytecodeBatch,
        ports: Option<&ProjectedStraddle>,
        ranks: RecordAxis,
        pointer: &Pointer,
    ) -> Result<Envelope, Box<dyn Error>> {
        batch.widths(ports, &mut self.widths)?;
        let digits_max = pointer.widths().len();
        let [address, parameters, mixing, output] = batch.framing(ports, None);
        let cache = self
            .prices
            .entry(PriceKey {
                parameters: parameters.loss,
                parameter_bits: parameters.bits,
                ranks,
                digits_max,
            })
            .or_default();
        let [mut native, mut occupied] = if let Some(prices) = cache.get(&self.widths) {
            prices.clone()
        } else {
            let prefix = [address, parameters, mixing].map(|phase| BinaryPhase {
                absorbed_blocks: 0,
                squeezed_blocks: 0,
                ..phase
            });
            let prices = bytecode_prices(&self.widths, Envelope::of(&prefix), ranks, digits_max)?;
            let _ = cache.insert(self.widths.clone(), prices.clone());
            prices
        };
        let add_framing = |bound: &mut Envelope, framing: &[BinaryPhase]| {
            for phase in framing {
                bound.absorbed += phase.absorbed_blocks;
                bound.squeezed += phase.squeezed_blocks;
                bound.longest = bound.longest.max(phase.squeezed_blocks);
            }
        };
        if let Some(native) = &mut native {
            add_framing(native, &[address, parameters, mixing, output]);
        }
        if let Some(occupied) = &mut occupied {
            add_framing(occupied, &batch.framing(ports, Some(pointer)));
            if let Some(native) = &mut native {
                native.enclose(occupied);
            }
        }
        native
            .or(occupied)
            .ok_or_else(|| "empty M record host domain".into())
    }
}

pub(super) fn bytecode_prices(
    widths: &[usize],
    mut running: Envelope,
    ranks: RecordAxis,
    digits_max: usize,
) -> Result<[Option<Envelope>; 2], Box<dyn Error>> {
    let mut prefix = Vec::with_capacity(widths.len() + 1);
    prefix.push(running.clone());
    for &degree in widths {
        running = running.then(&Envelope::of(&[BinaryPhase::round(degree)?]));
        prefix.push(running.clone());
    }
    let native = ranks
        .values()
        .any(|rank| rank.is_none())
        .then(|| running.clone());
    let rank_max = ranks.values().flatten().last().unwrap_or_default();
    let mut occupied = ranks.contains(0).then_some(running);
    let degrees = (1..=digits_max)
        .map(|digits| Ok(RecordRelation::new(digits)?.masked_degree()))
        .collect::<Result<BTreeSet<_>, Box<dyn Error>>>()?;
    for degree in degrees {
        let mut tail = Envelope::of(&[]);
        let mut heads = prefix.iter().rev().skip(1);
        let mut rounds = widths.iter().rev();
        for rank in 1..=rank_max {
            let width = degree.max(rounds.next().copied().unwrap_or(0));
            tail = Envelope::of(&[BinaryPhase::round(width)?]).then(&tail);
            let head = heads
                .next()
                .or_else(|| prefix.first())
                .ok_or("missing Bytecode prefix")?;
            if !ranks.contains(rank) {
                continue;
            }
            let bound = head.then(&tail);
            if let Some(occupied) = &mut occupied {
                occupied.enclose(&bound);
            } else {
                occupied = Some(bound);
            }
        }
    }
    Ok([native, occupied])
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) the shared Bytecode prefix and hosted tail match exhaustive rank and digit choices
    #[test]
    fn bytecode_tail_fold_keeps_exact_prices_and_inventory() -> Result<(), Box<dyn Error>> {
        use binary_jolt_arith::Addon;
        let configuration = Configuration::RV64I.with(Addon::Zicclsm).with(Addon::M);
        let layout = Layout::new_with_configuration(4, 10, 0, configuration)?;
        let batch = BytecodeBatch::new(10, &layout, Role::Single, true)?;
        let ports = project_straddle(10, &layout, Role::Single, [Some(0), Some(1)])?;
        let mut cache = BytecodeBounds::default();
        let ranks = [0, 1, 3, 8, 12];
        let actual = cache.bound(
            &batch,
            Some(&ports),
            RecordAxis::from_values(std::iter::once(None).chain(ranks.map(Some))),
            &m_pointer_ceiling(10)?,
        )?;
        let widths = cache.widths;
        let serialize =
            |bounds: Envelope| bounds.record("memory.bytecode", &[], Value::Null, Value::Null);
        let [address, parameters, mixing, output] = batch.framing(Some(&ports), None);
        let mut native = vec![address, parameters, mixing];
        native.extend(
            widths
                .iter()
                .copied()
                .map(BinaryPhase::round)
                .collect::<Result<Vec<_>, _>>()?,
        );
        native.push(output);
        let mut expected = Envelope::of(&native);
        for rank in ranks {
            for digits in 1..=10 {
                let degree = RecordRelation::new(digits)?.masked_degree();
                let rounds = widths.len().max(rank);
                let idle = rounds - widths.len();
                let [address, parameters, mixing, output] =
                    batch.framing(Some(&ports), Some(&Pointer::balanced(10, digits as u32)?));
                let mut phases = vec![address, parameters, mixing];
                for i in 0..rounds {
                    let native = i
                        .checked_sub(idle)
                        .and_then(|i| widths.get(i))
                        .copied()
                        .unwrap_or(0);
                    let hosted = if i >= rounds - rank { degree } else { 0 };
                    phases.push(BinaryPhase::round(native.max(hosted))?);
                }
                phases.push(output);
                expected.enclose(&Envelope::of(&phases));
            }
        }
        let (actual, expected) = (serialize(actual), serialize(expected));
        if actual != expected {
            return Err(format!(
                "Bytecode fold {actual} differs from exhaustive prices {expected}"
            )
            .into());
        }
        Ok(())
    }
}
