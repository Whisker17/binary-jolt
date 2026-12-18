use std::{
    collections::{btree_map::Entry, BTreeMap},
    error::Error,
    num::NonZeroU32,
};

use binary_jolt_arith::keccak::KeccakNative;
use binary_jolt_verifier::{
    admission::descriptor::{RegistrationDescriptor, KECCAK_SLOT},
    bitz::plan::Levels,
    test_utils::grind_audit::visit_exponent_phases,
};
use num::{BigInt, BigRational};
use serde_json::{json, Value};

use super::{algebraic_challenge_set, bitz::Forests, upper_dyadic, whir::exponents, Envelope};
use crate::{compose::Bound, exact::Dyadic};

#[derive(Default)]
pub(super) struct Axes(BTreeMap<usize, (u64, bool)>);

// Native phases depend on the largest local height and the partition bit.
// Several heights share one native geometry below the GKR floor.
fn native_choices(
    local: u64,
    mixed: bool,
) -> Result<impl Iterator<Item = (usize, bool)>, Box<dyn Error>> {
    let other = mixed.then_some(NonZeroU32::MIN);
    let mut native = 0u64;
    for log in exponents(local) {
        let height = NonZeroU32::new(u32::try_from(1u64 << log)?);
        let shape = KeccakNative::new([height, other]).ok_or("empty Keccak geometry")?;
        native |= 1 << shape.low();
    }
    Ok(exponents(native).map(move |low| (low, mixed)))
}

impl Axes {
    pub(super) fn extend(&mut self, row: &RegistrationDescriptor) {
        let fields = row.fields();
        if let Some(domain) = fields
            .record_domains
            .iter()
            .find(|d| d.key.component_slot == KECCAK_SLOT)
        {
            for trace in exponents(fields.sizes.trace_bits) {
                let (mask, absent) = self.0.entry(trace).or_default();
                *mask |= row.record_exponent_mask(domain, trace as u8);
                *absent |= domain.allow_absent;
            }
        }
    }

    pub(super) fn records(
        self,
        trace_mask: u64,
        xbigint_forest: Option<bool>,
        forests: &Forests,
        cache: &mut Bounds,
    ) -> Result<[Vec<Value>; 2], Box<dyn Error>> {
        let mut early = Vec::new();
        let mut late = Vec::new();
        for trace in exponents(trace_mask) {
            let (mask, absent) = self.0.get(&trace).copied().unwrap_or((0, true));
            let choices = native_choices(mask, false)?.chain(native_choices(mask, true)?);
            let mut arithmetic = xbigint_forest.map(|_| Envelope::of(&[]));
            let mut native = absent.then(|| Envelope::of(&[]));
            if let Some(xbigint) = xbigint_forest.filter(|_| absent) {
                enclose(&mut arithmetic, cache.bound(Some(xbigint), None, forests)?);
            }
            for choice in choices {
                enclose(&mut native, cache.bound(None, Some(choice), forests)?);
                if let Some(xbigint) = xbigint_forest {
                    let shared = cache.bound(Some(xbigint), Some(choice), forests)?;
                    enclose(&mut arithmetic, shared);
                    enclose(&mut native, &Envelope::of(&[]));
                }
            }
            let key = json!({"log_trace": trace});
            let rule = json!({"kind": "bound", "argument": "verifier_BitZ_and_Keccak_ticks"});
            let axes = json!({"short_rows_mask": mask, "sponge_rows_mask": mask, "allow_both_absent": absent});
            if let Some(bound) = arithmetic {
                let mut record = bound.record(
                    "spartan.integer-bitz",
                    &[
                        "ExponentColumn",
                        "ExponentSlot",
                        "ExponentRound",
                        "ExponentChild",
                        "EquationCombination",
                        "KeccakLow",
                        "KeccakTop",
                        "KeccakInitial",
                        "KeccakRound",
                        "KeccakProduct",
                        "TickRound",
                        "KeccakSlices",
                    ],
                    key.clone(),
                    rule.clone(),
                );
                record["axes"] = axes.clone();
                early.push(record);
            }
            if mask != 0 {
                let mut record = native.ok_or("empty Keccak domain")?.record(
                    "prepare_hosts.keccak",
                    &[
                        "KeccakLow",
                        "KeccakTop",
                        "KeccakInitial",
                        "KeccakRound",
                        "KeccakProduct",
                        "KeccakSlices",
                    ],
                    key,
                    rule,
                );
                record["axes"] = axes;
                late.push(record);
            }
        }
        Ok([early, late])
    }
}

fn enclose(envelope: &mut Option<Envelope>, next: &Envelope) {
    if let Some(envelope) = envelope {
        envelope.enclose(next);
    } else {
        *envelope = Some(next.clone());
    }
}

type Geometry = (Option<bool>, Option<(usize, bool)>);

#[derive(Default)]
pub(super) struct Bounds(BTreeMap<Geometry, Envelope>);

impl Bounds {
    fn bound(
        &mut self,
        xbigint: Option<bool>,
        keccak: Option<(usize, bool)>,
        forests: &Forests,
    ) -> Result<&Envelope, Box<dyn Error>> {
        let bound = match self.0.entry((xbigint, keccak)) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let absent = Levels::absent();
                let levels = if let Some(xbigint) = xbigint {
                    forests.chains(xbigint)?
                } else {
                    std::slice::from_ref(&absent)
                };
                entry.insert(project(levels, keccak)?)
            }
        };
        Ok(bound)
    }
}

fn project(levels: &[Levels], keccak: Option<(usize, bool)>) -> Result<Envelope, Box<dyn Error>> {
    let pristine = Envelope::of(&[]);
    let mut bound = None;
    let mut rows = Vec::new();
    let mut emissions = Vec::new();
    let mut prices = Vec::new();
    let mut product_prices = BTreeMap::new();
    let (denominator, _) = algebraic_challenge_set("KeccakProduct", None)?;
    for levels in levels {
        let mut inventory = pristine.clone();
        emissions.clear();
        prices.clear();
        visit_exponent_phases(levels, keccak, &mut rows, |phase, product| {
            inventory.absorbed += phase.absorbed_blocks;
            inventory.squeezed += phase.squeezed_blocks;
            inventory.longest = inventory.longest.max(phase.squeezed_blocks);
            if phase.loss != 0 {
                emissions.push((phase.bits, phase.loss, product));
            }
        })?;
        for &(bits, loss, product) in &emissions {
            let price = if product {
                match product_prices.entry(loss) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(upper_dyadic(&BigRational::new(
                        BigInt::from(loss),
                        denominator.clone(),
                    ))?),
                }
                .clone()
            } else {
                Dyadic::units(loss)
            };
            prices.push((bits, price));
        }
        inventory.bound = Bound::of(&prices);
        enclose(&mut bound, &inventory);
    }
    bound.ok_or_else(|| "empty arithmetic domain".into())
}

// keep: (c) local singletons cost one native GKR floor, including mixed batches
#[test]
fn singleton_native_charges() -> Result<(), Box<dyn Error>> {
    let local = (1 << 11) - 1;
    assert!(native_choices(local, false)?.eq([(9, false), (10, false)]));
    assert!(native_choices(local, true)?.eq([(8, true), (9, true), (10, true)]));
    assert!(native_choices(0, false)?.next().is_none());
    Ok(())
}
