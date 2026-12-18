use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    error::Error,
};

use binary_jolt_arith::{
    family::segments::has_growth, straddle::Family, FamilyKind, SHEET_COLUMNS,
};
use binary_jolt_verifier::{
    admission::{
        bounds::MAX_FRONTEND_ELEMENTS,
        descriptor::{
            exponent_mask, Certificate, RecordKey, RegistrationDescriptor, INTEGER_SLOT,
            KECCAK_SLOT,
        },
    },
    bitz::{
        bridge::gf::{SOURCES, ZBC_SOURCES},
        plan::{IntegerClass, BIGINT_CLASSES},
    },
    grinding::{phase, phase_bits, PhaseGroups},
    test_utils::grind_audit::{
        binary_bridge_phases, column_phases, retained_link_phase, retained_port_links, BinaryPhase,
    },
};
use serde_json::{json, Value};

use super::{whir::exponents, Envelope};
use crate::{compose::Bound, exact::Dyadic};

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RecordAxis {
    mask: u64,
    absent: bool,
}

impl RecordAxis {
    pub(super) fn from_values(values: impl IntoIterator<Item = Option<usize>>) -> Self {
        let mut axis = Self::default();
        for value in values {
            if let Some(height) = value {
                axis.mask |= 1 << height;
            } else {
                axis.absent = true;
            }
        }
        axis
    }

    pub(super) fn contains(self, height: usize) -> bool {
        self.mask & (1 << height) != 0
    }

    pub(super) fn values(self) -> impl Iterator<Item = Option<usize>> {
        self.absent
            .then_some(None)
            .into_iter()
            .chain(exponents(self.mask).map(Some))
    }

    pub(super) fn extend(&mut self, row: &RegistrationDescriptor, trace: usize, key: RecordKey) {
        let domain = row
            .fields()
            .record_domains
            .iter()
            .find(|records| records.key == key);
        if let Some(domain) = domain {
            self.mask |= row.record_exponent_mask(domain, trace as u8);
            self.absent |= domain.allow_absent;
        } else {
            self.absent = true;
        }
    }

    // A family table uses the padded sum of class capacities, bounded by the trace.
    pub(super) fn extend_family(
        &mut self,
        row: &RegistrationDescriptor,
        trace: usize,
        family: FamilyKind,
    ) {
        let mut total = 0u64;
        let mut optional = true;
        for domain in &row.fields().record_domains {
            if domain
                .key
                .record_type()
                .is_some_and(|ty| ty.family() == family)
            {
                total = total
                    .saturating_add(domain.max_real_records)
                    .min(1 << trace);
                optional &= domain.allow_absent;
            }
        }
        if total > 0 {
            self.mask |= exponent_mask(0, total.next_power_of_two().ilog2() as u8);
        }
        self.absent |= optional;
    }

    pub(super) fn extend_straddles(
        axes: &mut [Self; 2],
        row: &RegistrationDescriptor,
        trace: usize,
    ) {
        for (axis, family) in axes
            .iter_mut()
            .zip([FamilyKind::StraddleLoad, FamilyKind::StraddleStore])
        {
            axis.extend_family(row, trace, family);
        }
    }

    pub(super) fn describe(self) -> Value {
        json!({ "record_rows_mask": self.mask, "allow_absent": self.absent })
    }

    pub(super) fn include(&mut self, other: Self) {
        self.mask |= other.mask;
        self.absent |= other.absent;
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TraceAxes {
    pub(super) binary: [RecordAxis; 2],
    pub(super) straddle: Option<[RecordAxis; 2]>,
    pub(super) keccak: Option<[RecordAxis; 2]>,
    pub(super) bigint: Option<[RecordAxis; BIGINT_CLASSES]>,
}

#[derive(Default)]
pub(super) struct Axes {
    by_trace: BTreeMap<usize, TraceAxes>,
}

impl Axes {
    pub(super) fn traces(&self) -> impl Iterator<Item = (usize, TraceAxes)> + '_ {
        self.by_trace.iter().map(|(&trace, &axes)| (trace, axes))
    }

    pub(super) fn extend(&mut self, row: &RegistrationDescriptor) {
        let fields = row.fields();
        let configuration = fields.configuration;
        if !(configuration.zbc()
            || configuration.xgf128()
            || configuration.zicclsm()
            || configuration.xkeccak()
            || configuration.xbigint())
        {
            return;
        }
        for trace in exponents(fields.sizes.trace_bits) {
            let axes = self.by_trace.entry(trace).or_default();
            let extend = |axis: &mut RecordAxis, component_slot, class_id| {
                axis.extend(
                    row,
                    trace,
                    RecordKey {
                        component_slot,
                        class_id,
                    },
                );
            };
            for (axis, family) in axes
                .binary
                .iter_mut()
                .zip([FamilyKind::GfMultiply, FamilyKind::CarrylessMultiply])
            {
                axis.extend_family(row, trace, family);
            }
            if configuration.zicclsm() {
                RecordAxis::extend_straddles(axes.straddle.get_or_insert_default(), row, trace);
            }
            if configuration.xkeccak() {
                for axis in axes.keccak.get_or_insert_default() {
                    extend(axis, KECCAK_SLOT, 0);
                    axis.absent = true;
                }
            }
            if configuration.xbigint() {
                let classes = IntegerClass::ALL
                    .into_iter()
                    .skip(IntegerClass::COUNT - BIGINT_CLASSES);
                for (axis, class) in axes.bigint.get_or_insert_default().iter_mut().zip(classes) {
                    extend(axis, INTEGER_SLOT, class as u16);
                }
            }
        }
    }

    pub(super) fn products(&self) -> Result<[Vec<Value>; 2], Box<dyn Error>> {
        let mut slots = Vec::new();
        let mut columns = Vec::new();
        for (trace, axes) in self.traces() {
            if !axes.has_products() {
                continue;
            }
            let gather = axes.product_slots()?;
            let mut reads = Envelope::of(&[]);
            // Each active table sends its pushed weights, Inc and coverage.
            // Xgf128 also opens three high words.
            for (axis, fields) in axes
                .binary
                .into_iter()
                .zip([SOURCES.len() + 5, ZBC_SOURCES.len() + 2])
            {
                if axis.mask != 0 {
                    reads = reads.then(&Envelope::of(&[BinaryPhase::scheduled(1, 0, 1, fields)]));
                }
            }
            let key = json!({"log_trace": trace});
            let rule =
                json!({"kind": "bound", "argument": "binary_product_membership_and_gathers"});
            let mut record =
                gather.record("router.slots", &["BinaryGather"], key.clone(), rule.clone());
            record["axes"] = json!(axes.binary.map(RecordAxis::describe));
            let mut column = reads.record("router.cycles.after", &["BinaryColumnRead"], key, rule);
            column["axes"] = record["axes"].clone();
            slots.push(record);
            columns.push(column);
        }
        Ok([slots, columns])
    }

    pub(super) fn straddle_checks(&self) -> Result<[Vec<Value>; 2], Box<dyn Error>> {
        let mut slots = Vec::new();
        let mut cycles = Vec::new();
        for (trace, axes) in self.traces() {
            let Some([load, store]) = axes.straddle else {
                continue;
            };
            let slot = slot_bound([load, store], !axes.has_products(), |index, axis, last| {
                straddle_values(Family::ALL[index], axis, last)
            })?;
            let weights = [load, store]
                .into_iter()
                .filter(|axis| axis.mask != 0)
                .count();
            let key = json!({"log_trace": trace});
            let axes =
                json!({"straddle_load": load.describe(), "straddle_store": store.describe()});
            let rule = json!({"kind": "bound", "argument": "misaligned_value_points_and_gathers"});
            let mut values = slot.record(
                "router.slots",
                &["StraddleValue", "StraddleGather"],
                key.clone(),
                rule.clone(),
            );
            values["axes"] = axes.clone();
            slots.push(values);
            let phase = BinaryPhase::scheduled(u64::from(weights != 0), 0, weights, weights);
            let mut pushed = Envelope::of(&[phase]).record(
                "router.cycles.after",
                &["StraddleWeights"],
                key,
                rule,
            );
            pushed["axes"] = axes;
            cycles.push(pushed);
        }
        Ok([slots, cycles])
    }

    pub(super) fn records(self, cache: &mut Records) -> Result<Vec<Value>, Box<dyn Error>> {
        let mut link_records = Vec::new();
        for (trace, axes) in self.by_trace {
            let link = match cache.0.entry(axes) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(bounds(axes)?),
            };
            let key = json!({"log_trace": trace});
            if link.bound.k != 0 {
                let mut record = link.clone().record(
                    "router.cycles",
                    &["Link"],
                    key,
                    json!({"kind": "bound", "argument": "shared_link_prices_over_integer_loss_interval"}),
                );
                record["axes"] = json!({});
                if let Some([load, store]) = axes.straddle {
                    record["axes"]["straddle_load"] = load.describe();
                    record["axes"]["straddle_store"] = store.describe();
                }
                if let Some([short, sponge]) = axes.keccak {
                    record["axes"]["keccak"] =
                        json!({"short": short.describe(), "sponge": sponge.describe()});
                }
                if let Some(axes) = axes.bigint {
                    record["axes"]["xbigint"] = json!(axes.map(RecordAxis::describe));
                }
                link_records.push(record);
            }
        }
        Ok(link_records)
    }
}

impl TraceAxes {
    fn has_products(&self) -> bool {
        self.binary.iter().any(|axis| axis.mask != 0)
    }

    fn product_slots(&self) -> Result<Envelope, Box<dyn Error>> {
        // A straddle value point always starts with a nonce. Only an absent
        // straddle pair lets the final binary gather share the slot mix.
        let can_mix = self
            .straddle
            .is_none_or(|axes| axes.iter().all(|axis| axis.absent));
        let can_follow = self
            .straddle
            .is_some_and(|axes| axes.iter().any(|axis| axis.mask != 0));
        slot_bound(self.binary, can_mix, |_, axis, last| {
            let mut bound = None::<Envelope>;
            let mixes: &[bool] = if !last || !can_mix {
                &[false]
            } else if can_follow {
                &[false, true]
            } else {
                &[true]
            };
            for &mix in mixes {
                for m in exponents(axis.mask) {
                    let phase = binary_bridge_phases(m, mix)?;
                    enclose(&mut bound, Envelope::of(&[phase]));
                }
            }
            bound.ok_or_else(|| "empty binary product domain".into())
        })
    }
}

fn enclose(bound: &mut Option<Envelope>, price: Envelope) {
    if let Some(bounds) = bound {
        bounds.enclose(&price);
    } else {
        *bound = Some(price);
    }
}

// Only the last active family can share its gather with the slot multipliers.
fn slot_bound(
    axes: [RecordAxis; 2],
    mix_when_empty: bool,
    price: impl Fn(usize, RecordAxis, bool) -> Result<Envelope, Box<dyn Error>>,
) -> Result<Envelope, Box<dyn Error>> {
    let mut bound = None;
    for present in [[false, false], [true, false], [false, true], [true, true]] {
        if present.into_iter().zip(axes).any(
            |(live, axis)| {
                if live {
                    axis.mask == 0
                } else {
                    !axis.absent
                }
            },
        ) {
            continue;
        }
        let last = present.iter().rposition(|&live| live);
        let mut run = if last.is_none() && mix_when_empty {
            Envelope::of(&[BinaryPhase::scheduled(1, 0, 2, 0); 2])
        } else {
            Envelope::of(&[])
        };
        for (i, axis) in axes.into_iter().enumerate() {
            if present[i] {
                run = run.then(&price(i, axis, Some(i) == last)?);
            }
        }
        enclose(&mut bound, run);
    }
    bound.ok_or_else(|| "no admissible gather occupancy".into())
}

/// Enclose each height separately: the normalized loss can peak just before
/// a grind increase. The final gather includes the slot multipliers.
fn straddle_values(
    family: Family,
    axis: RecordAxis,
    last: bool,
) -> Result<Envelope, Box<dyn Error>> {
    let slot = usize::from(family == Family::StraddleStore);
    let gather = PhaseGroups::straddle_gather(slot, last);
    let gather_loss = phase::loss(&gather.groups);
    let gather_bits = phase_bits(gather_loss)?.map_or(0, |b| u32::from(b.get()));
    let mut bound = None::<Envelope>;
    for records in exponents(axis.mask) {
        let width = Certificate::straddle_value_width(family, records);
        let loss = width as u64;
        let bits = phase_bits(loss)?.map_or(0, |bits| u32::from(bits.get()));
        let priced = Envelope::of(&[
            BinaryPhase::scheduled(loss, bits, width, 0),
            BinaryPhase::scheduled(gather_loss, gather_bits, gather.elements(), 3 + slot),
        ]);
        enclose(&mut bound, priced);
    }
    bound.ok_or_else(|| "empty misaligned value domain".into())
}

#[derive(Default)]
pub(super) struct Records(BTreeMap<TraceAxes, Envelope>);

fn bounds(axes: TraceAxes) -> Result<Envelope, Box<dyn Error>> {
    let minimum = |axis: RecordAxis| axis.values().next().flatten();
    let maximum = |axis: RecordAxis| axis.values().last().flatten();
    let ports = |select: fn(RecordAxis) -> Option<usize>| {
        retained_port_links(
            axes.straddle.map(|axes| axes.map(select)),
            axes.keccak.unwrap_or_default().map(select),
            axes.bigint.unwrap_or_default().map(select),
        )
    };
    let [low, high] = [ports(minimum)?, ports(maximum)?];
    let low = retained_link_phase(&low)?;
    let high = retained_link_phase(&high)?;
    phase_interval(low.as_slice(), high.as_slice())
}

pub(super) fn phase_interval(
    low: &[BinaryPhase],
    high: &[BinaryPhase],
) -> Result<Envelope, Box<dyn Error>> {
    let mut envelope = Envelope::of(high);
    envelope.enclose(&Envelope::of(low));
    if let [high] = high {
        // At fixed grind bits both errors increase with loss. Include the last
        // loss before each price jump, preserving the first interval's minimum bits.
        let mut loss = low.first().map_or(1, |phase| phase.loss);
        while loss < high.loss {
            let bits = phase_bits(loss)?.map_or(0, |bits| u32::from(bits.get()));
            let last = (1u64 << bits).min(high.loss - 1);
            envelope
                .bound
                .enclose(&Bound::of(&[(bits, Dyadic::units(last))]));
            loss = last + 1;
        }
    }
    Ok(envelope)
}

pub(super) fn column_records(
    row: &RegistrationDescriptor,
    table: &mut BTreeMap<String, Value>,
) -> Result<BTreeSet<String>, Box<dyn Error>> {
    let fields = row.fields();
    let max_native = fields.native_policy.native_sheets_max.ilog2() as usize;
    let max_native = max_native.min((MAX_FRONTEND_ELEMENTS / SHEET_COLUMNS).ilog2() as usize);
    let mut references = BTreeSet::new();
    for committed_rows in exponents(fields.sizes.committed_row_bits) {
        for trace in exponents(fields.sizes.trace_bits).take_while(|trace| *trace < committed_rows)
        {
            let committed = committed_rows - trace;
            for native in (0..=max_native).take_while(|&native| has_growth(committed, native)) {
                let id = format!("{committed}/{native}");
                if !table.contains_key(&id) {
                    let phases = column_phases(committed, SHEET_COLUMNS << native)?;
                    let key =
                        json!({"log_committed_sheets": committed, "log_trace_sheets": native});
                    let rule = json!({"kind": "bound", "argument": "column_continuation_schedule"});
                    let record = Envelope::of(&phases).record(
                        "open.columns",
                        &["Delta", "BatchMixing", "Rounds"],
                        key,
                        rule,
                    );
                    let _ = table.insert(id.clone(), record);
                }
                let _ = references.insert(id);
            }
        }
    }
    Ok(references)
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (b) only the last active gather shares its squeeze with the slot mix
    #[test]
    fn binary_slot_prices_follow_active_families() -> Result<(), Box<dyn Error>> {
        let absent = RecordAxis::from_values([None]);
        for (m, earlier, last) in [(0, 1, 1), (1, 1, 2), (2, 2, 2)] {
            let live = RecordAxis::from_values([Some(m)]);
            let gather = (earlier, Dyadic::units(m as u64 + 1));
            for binary in [[live, absent], [absent, live], [live, live]] {
                for follow in [false, true] {
                    let axes = TraceAxes {
                        binary,
                        straddle: follow.then_some([live, absent]),
                        ..Default::default()
                    };
                    let mut phases = Vec::new();
                    if binary == [live, live] {
                        phases.push(gather.clone());
                    }
                    phases.push(if follow {
                        gather.clone()
                    } else {
                        (last, Dyadic::units(m as u64 + 2))
                    });
                    let expected = Bound::of(&phases);
                    let actual = axes.product_slots()?.bound;
                    assert_eq!(actual.bits, expected.bits);
                    assert_eq!(actual.eta, expected.eta);
                    assert_eq!(actual.fv, expected.fv);
                }
            }
            let optional = RecordAxis::from_values([None, Some(m)]);
            let axes = TraceAxes {
                binary: [optional; 2],
                ..Default::default()
            };
            assert_eq!(axes.product_slots()?.bound.bits, 0);
        }
        Ok(())
    }

    // keep: (c) the seventh store coordinate crosses a grind boundary at height two
    #[test]
    fn straddle_value_points_price_the_word_index() -> Result<(), Box<dyn Error>> {
        let axis = RecordAxis::from_values([Some(2)]);
        let load = straddle_values(Family::StraddleLoad, axis, false)?;
        let store = straddle_values(Family::StraddleStore, axis, true)?;
        let alone = straddle_values(Family::StraddleLoad, axis, true)?;
        assert_eq!(
            (load.bound.bits, alone.bound.bits, store.bound.bits),
            (3, 4, 5)
        );
        assert_eq!((load.absorbed, alone.absorbed, store.absorbed), (4, 5, 6));
        let optional = RecordAxis::from_values([None, Some(2)]);
        let axes = Axes {
            by_trace: BTreeMap::from([(
                2,
                TraceAxes {
                    straddle: Some([optional; 2]),
                    ..Default::default()
                },
            )]),
        };
        let [slots, _] = axes.straddle_checks()?;
        assert_eq!(slots[0]["bits_min"], 0);
        Ok(())
    }

    // keep: (b) a shared Link price can peak inside a record-height interval
    #[test]
    fn link_bound_includes_the_price_before_a_grind_increase() -> Result<(), Box<dyn Error>> {
        let envelope = phase_interval(
            &[BinaryPhase::scheduled(7, 3, 7, 0)],
            &[BinaryPhase::scheduled(9, 4, 9, 0)],
        )?;
        assert_eq!(envelope.bound.eta, Dyadic::units(1u32));
        assert_eq!(envelope.bound.bits, 3);
        Ok(())
    }
}
