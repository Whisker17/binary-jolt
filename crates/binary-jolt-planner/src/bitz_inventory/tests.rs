#![expect(
    clippy::unwrap_used,
    reason = "independent ledger fixtures and admitted test layouts"
)]

use super::{Event, Inventory, Site};
use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, Layout};
use binary_jolt_verifier::bitz::exponent::batch::Batch;
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::{Levels, PrimeSource};
use binary_jolt_verifier::bitz::prepared::{plan_records, PinnedArithmetic, PreparedInteger};
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::error::ProofDecodeError;
use binary_jolt_verifier::grinding::{BitzSite, Coordinates, PhasePrice, PhaseTable, RowSite};
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::statement::FamilyDescriptor;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Ledger {
    rows: Vec<LedgerRow>,
}

#[derive(Debug, Deserialize)]
struct LedgerRow {
    counts: BTreeMap<String, u64>,
    log_t: u8,
    events: Vec<(String, u32, usize)>,
    nonopening_hashes: String,
    auxiliary_hashes: String,
}

fn ledger_events<'a>(events: impl Iterator<Item = &'a Event>) -> BTreeMap<(String, u32), usize> {
    let mut totals = BTreeMap::new();
    for event in events {
        let label = format!("{:?}", event.site);
        let site = label.split_whitespace().next().unwrap();
        *totals.entry((site.to_owned(), event.bits)).or_default() += event.count;
    }
    totals
}

fn check_phase_inventory(
    descriptor: &FamilyDescriptor,
    inventory: &Inventory,
    binary_gather_bits: &[u32],
) {
    let prepared = PreparedInteger::new(descriptor).unwrap();
    let q = match prepared.plan().unwrap().schedule.prime {
        PrimeSource::Fixed { q0, .. } => q0,
        PrimeSource::Sampled { low, .. } => low + 1,
    };
    let mut actual = BTreeMap::<(String, u32), usize>::new();
    let mut pre_q_work = 0;
    for row in PhaseTable::record_rows_for_prepared(descriptor, Some(&prepared)).unwrap() {
        let RowSite::Bitz(site) = row.site else {
            continue;
        };
        let realized = row.realize(Some(q)).unwrap();
        let bits = realized.applied_bits;
        if !matches!(row.price, PhasePrice::PrimeField { .. }) {
            pre_q_work += realized.expected_hashes();
        }
        if matches!(
            row.price,
            PhasePrice::IntegerPrime { .. } | PhasePrice::Whir { .. }
        ) {
            assert_eq!(bits, realized.required_bits, "{site:?}");
        }
        let shared = row.shared.iter().map(|(_, n)| n).sum::<usize>();
        let count = if bits > 0 {
            realized.positive_grinds()
        } else {
            match (site, row.coordinates) {
                (BitzSite::Membership | BitzSite::PointerCertificate, _) => row.executions,
                (
                    BitzSite::FqJoint
                    | BitzSite::EquationCombination
                    | BitzSite::SparsePrologue
                    | BitzSite::AuxiliaryBridge
                    | BitzSite::AuxiliaryFold { .. }
                    | BitzSite::AuxiliaryQueries { .. }
                    | BitzSite::AuxiliaryBatch { .. }
                    | BitzSite::AuxiliaryClosing,
                    _,
                ) => 1,
                (_, Coordinates::Fixed(count)) => count - shared,
                (_, Coordinates::PrimeSampler) => 1,
                (_, Coordinates::KeccakProduct { .. }) => unreachable!(),
            }
        };
        *actual.entry((format!("{site:?}"), bits)).or_default() += count;
        for (site, coordinates) in row.shared {
            if site == BitzSite::ColumnReadCoefficients {
                assert_eq!(coordinates, prepared.read_plan().len());
                continue;
            }
            let count = if matches!(site, BitzSite::AuxiliaryBatch { .. } | BitzSite::Membership) {
                1
            } else {
                coordinates
            };
            *actual.entry((format!("{site:?}"), 0)).or_default() += count;
        }
    }

    let mut expected = BTreeMap::new();
    let mut inventory_work = 0;
    for &event in inventory
        .events()
        .iter()
        .filter(|event| !matches!(event.site, Site::Keccak(_)))
    {
        if !matches!(
            event.site,
            Site::FqJoint | Site::FqOuter | Site::FqLambda | Site::FqInner
        ) {
            inventory_work += event.expected_hashes().unwrap();
        }
        let key = (format!("{:?}", event.site), event.bits);
        if event.bits == 0 && event.site == Site::PrimeProjection && !actual.contains_key(&key) {
            assert_eq!(event.count, 1);
            continue;
        }
        *expected.entry(key).or_default() += event.count;
    }
    // The front end counts binary gathers separately from the integer inventory.
    for &bits in binary_gather_bits {
        *expected
            .entry(("BinaryGather".to_owned(), bits))
            .or_default() += 1;
        inventory_work += 1u128 << bits;
    }
    actual.retain(|_, count| *count != 0);
    assert_eq!(actual, expected);
    assert_eq!(pre_q_work, inventory_work);
}

// keep: (d) pre-prime integer and WHIR events and hash work match the independent BitZ budget ledger
#[test]
fn inventory_matches_the_independent_integer_and_real_whir_ledger() {
    let ledger: Ledger = serde_json::from_str(include_str!(
        "../../../binary-jolt-verifier/tests/fixtures/bitz_budget.json"
    ))
    .unwrap();
    for row in ledger.rows {
        let counts =
            MOpcode::ALL.map(|opcode| row.counts.get(&format!("{opcode:?}")).copied().unwrap_or(0));
        let log_t = row.log_t;
        let plan = plan_records(&counts, log_t).unwrap().unwrap();
        let layout = IntegerLayout::new(&counts).unwrap();
        let arithmetic = PinnedArithmetic::from_layout(layout, plan).unwrap();
        let inventory = Inventory::for_arithmetic(&arithmetic).unwrap();
        let expected = row
            .events
            .iter()
            .map(|(site, bits, count)| ((site.clone(), *bits), *count))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            ledger_events(inventory.events().iter()),
            expected,
            "{row:?}"
        );
        let nonopening_hashes = row.nonopening_hashes.parse::<u128>().unwrap();
        let auxiliary_hashes = row.auxiliary_hashes.parse::<u128>().unwrap();
        assert_eq!(inventory.nonopening_hashes().unwrap(), nonopening_hashes);
        assert_eq!(inventory.auxiliary_hashes().unwrap(), auxiliary_hashes);

        let mut protected = expected;
        protected.retain(|(_, bits), _| *bits != 0);
        let standalone = Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Xgf128)
            .with(Addon::Zbc);
        // At m = 1, Xgf128 has loss 2 before the Zbc nonce. Zbc shares the
        // slot mix and has loss 3. Empty tables draw neither gather.
        for (configuration, binary_exponent, gather_bits) in [
            (standalone, 0, &[][..]),
            (standalone, 2, &[1, 2]),
            (standalone.with(Addon::Xkeccak), 2, &[1, 2]),
        ] {
            let layout = Layout::new_with_configuration(6, 13, 0, configuration).unwrap();
            let entries = FamilyEntry::of(configuration);
            let exponents = FamilyEntry::exponent_slots(&entries)
                .map(|(entry, slot)| match (entry.kind, slot) {
                    (2, 0) => 10,
                    (1 | 4, 0) => binary_exponent,
                    _ => 0,
                })
                .collect::<Vec<_>>();
            let descriptor = FamilyDescriptor::segment_geometry(
                &layout,
                usize::from(log_t.max(10)),
                &entries,
                &exponents,
            )
            .unwrap()
            .with_integer_counts(&counts)
            .unwrap();
            let composed = Inventory::for_descriptor(&descriptor).unwrap().unwrap();
            check_phase_inventory(&descriptor, &composed, gather_bits);
            assert_eq!(composed.auxiliary_hashes().unwrap(), auxiliary_hashes);
            let levels = &arithmetic.plan.schedule.levels;
            let shape = Chains::of_families(Some(levels), &descriptor)
                .unwrap()
                .keccak_shape();
            let mut expected = protected.clone();
            let native_hashes = shape.map_or(0, |shape| {
                let layers = Batch::new(levels).layers();
                let layer_count = layers.len();
                let shared = layer_count.min(shape.depth());
                assert_ne!(shared, 0);
                let width = shape.y_vars() + 11;
                let bits = |degree: u32| (degree - 1).bit_width();
                for layer in layers.skip(layer_count - shared) {
                    let n = layer.parent_vars();
                    if n != 0 {
                        *expected
                            .get_mut(&("ExponentRound".into(), bits(4)))
                            .unwrap() -= n;
                        *expected.entry(("TickRound".into(), bits(5))).or_default() += n;
                    }
                    *expected.entry(("TickRound".into(), bits(3))).or_default() +=
                        width.saturating_sub(n);
                }
                let slot_rounds = shape.slot_log() * (1 + usize::from(shape.segments() > 1));
                let layer_rounds = (shape.depth() - shared) * width;
                16 + 8
                    + (shape.depth() as u128) * (64 + 2)
                    + 4 * layer_rounds as u128
                    + 2 * (4 + slot_rounds) as u128
            });
            expected.retain(|_, count| *count != 0);
            let actual = ledger_events(composed.events().iter().filter(|event| {
                event.bits != 0
                    && !matches!(
                        event.site,
                        Site::Membership | Site::PointerCertificate | Site::Keccak(_)
                    )
            }));
            assert_eq!(actual, expected, "{row:?}, {configuration:?}");
            let hashes = |predicate: fn(Site) -> bool| -> u128 {
                composed
                    .events()
                    .iter()
                    .filter(|event| predicate(event.site))
                    .map(|event| event.expected_hashes().unwrap())
                    .sum()
            };
            assert_eq!(
                hashes(|site| matches!(site, Site::Keccak(_))),
                native_hashes
            );
            let expected_hashes = expected
                .iter()
                .map(|((_, bits), &count)| (count as u128) << bits)
                .sum::<u128>()
                - auxiliary_hashes;
            if shape.is_none() {
                assert_eq!(expected_hashes, nonopening_hashes);
            }
            let bridge_hashes =
                hashes(|site| matches!(site, Site::Membership | Site::PointerCertificate));
            assert_eq!(
                composed.nonopening_hashes().unwrap(),
                expected_hashes + native_hashes + bridge_hashes
            );
        }
    }
}

// keep: (c) reference block sizes match every BitZ row and the pre-q hash budget
#[test]
fn phase_table_matches_the_block_inventory() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let layout = Layout::new_with_configuration(19, 26, 0, configuration).unwrap();
    let families = FamilyEntry::of(configuration);
    let exponents = FamilyEntry::exponent_slots(&families)
        .map(|(family, slot)| {
            if family.kind == 2 && slot == 0 {
                1 + family.n_min()
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    for (log_t, mul, mulhu) in [
        (24, 1_461_552, 1_359_824),
        (25, 2_918_486, 2_715_459),
        (26, 5_839_385, 5_433_113),
    ] {
        let counts = MOpcode::ALL.map(|opcode| match opcode {
            MOpcode::MUL => mul,
            MOpcode::MULHU => mulhu,
            _ => 0,
        });
        let descriptor = FamilyDescriptor::new(&layout, log_t, &families, &exponents)
            .unwrap()
            .with_integer_counts(&counts)
            .unwrap();
        let inventory = Inventory::for_descriptor(&descriptor).unwrap().unwrap();
        check_phase_inventory(&descriptor, &inventory, &[]);
    }
}

// keep: (d) exponent draws follow the wire order across empty axes, slots and layers
#[test]
fn exponent_inventory_orders_draws_and_handles_empty_axes() {
    for (n, rows, expected) in [
        (0, &[][..], &[][..]),
        (
            1,
            &[1][..],
            &[
                (Site::ExponentChild { layer: 0 }, 1, 1),
                (Site::EquationCombination, 0, 1),
            ][..],
        ),
        (
            2,
            &[1][..],
            &[
                (Site::ExponentColumn, 0, 1),
                (Site::ExponentRound { layer: 0 }, 2, 1),
                (Site::ExponentChild { layer: 0 }, 1, 1),
                (Site::EquationCombination, 0, 1),
            ][..],
        ),
        (
            9,
            &[8, 8][..],
            &[
                (Site::ExponentColumn, 0, 1),
                (Site::ExponentSlot, 1, 1),
                (Site::ExponentRound { layer: 0 }, 2, 3),
                (Site::ExponentChild { layer: 0 }, 1, 1),
                (Site::ExponentRound { layer: 1 }, 2, 5),
                (Site::ExponentChild { layer: 1 }, 1, 1),
                (Site::ExponentRound { layer: 2 }, 2, 7),
                (Site::ExponentChild { layer: 2 }, 1, 1),
                (Site::ExponentRound { layer: 3 }, 2, 9),
                (Site::ExponentChild { layer: 3 }, 1, 1),
                (Site::EquationCombination, 0, 1),
            ][..],
        ),
    ] {
        let levels = Levels::try_from((n, rows.to_vec())).unwrap();
        let mut inventory = Inventory::default();
        inventory
            .exponent(&levels, Chains::new(Some(&levels), None))
            .unwrap();
        let events = inventory
            .events()
            .iter()
            .map(|event| (event.site, event.bits, event.count))
            .collect::<Vec<_>>();
        assert_eq!(events, expected, "n={n}, rows={rows:?}");
    }
}

// keep: (e) Inventory rejects grinding sites above class limits
#[test]
fn zero_grind_is_free_and_class_maxima_fail_closed() {
    assert_eq!(
        Event {
            site: Site::FqJoint,
            bits: 0,
            count: 1
        }
        .expected_hashes(),
        Ok(0)
    );
    assert!(matches!(
        Event {
            site: Site::PrimeProjection,
            bits: 26,
            count: 1
        }
        .expected_hashes(),
        Err(ProofDecodeError::GrindingDifficulty { bits: 26 })
    ));
    assert!(matches!(
        Event {
            site: Site::FqOuter,
            bits: 23,
            count: 1
        }
        .expected_hashes(),
        Err(ProofDecodeError::GrindingDifficulty { bits: 23 })
    ));
    assert!(matches!(
        Event {
            site: Site::AuxiliaryBridge,
            bits: 21,
            count: 1
        }
        .expected_hashes(),
        Err(ProofDecodeError::GrindingDifficulty { bits: 21 })
    ));
}
