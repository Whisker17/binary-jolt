//! The lane route template generator: the route builder's lane routes of every
//! configuration mask, with the layout-dependent `Variant` wires recorded symbolically.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::wildcard_enum_match_arm,
    reason = "a test generator over valid layouts, failing on any builder error"
)]

use super::{Reference, INACTIVE, MASKS, NO_PATTERN, SECTIONS, WORDS};
use crate::admission::bounds::MAX_ROUTE_ENTRIES_PER_ROUTER;
use crate::ids::Router;
use crate::public::routes::builder::{Builder, Symbols};
use crate::public::routes::{cancel_even_runs, RouteEntry, RouteRuns, ROUTERS};
use binary_jolt_arith::{Chunk, Configuration, Layout};
use std::collections::BTreeMap;

type Wires = Vec<(usize, Reference)>;

/// Interns `value` in `values`, returning its index.
fn intern<T: Ord + Clone>(values: &mut Vec<T>, index: &mut BTreeMap<T, usize>, value: T) -> usize {
    *index.entry(value.clone()).or_insert_with(|| {
        values.push(value);
        values.len() - 1
    })
}

#[derive(Default)]
struct Interned<T> {
    values: Vec<T>,
    index: BTreeMap<T, usize>,
}
impl<T: Ord + Clone> Interned<T> {
    fn get(&mut self, value: T) -> usize {
        intern(&mut self.values, &mut self.index, value)
    }
}

/// `(meaning, entries, pattern)` of a pseudo-selector.
type Key = (usize, Vec<(usize, usize)>, Option<usize>);

/// One mask's builder output: the entries before cancellation and the symbolic wires.
fn build(configuration: Configuration, straddle_load: bool) -> ([Vec<RouteEntry>; 5], Symbols) {
    let log_K_ram = configuration.min_log_ram().max(12);
    let layout = Layout::new_with_configuration(8, log_K_ram, 0, configuration).unwrap();
    let mut builder = Builder::new(&layout, straddle_load);
    builder.symbols = Some(Symbols::default());
    builder.collect().unwrap();
    let symbols = builder.symbols.take().unwrap();
    // A RAM address digit bit has at most `2^5` set digits of a six-bit chunk's 63.
    let widest = Chunk::new(0, 6).unwrap().indicators().div_ceil(2);
    let symbolic = symbols
        .wires
        .iter()
        .map(|(reference, ..)| match reference {
            Reference::RamAddress(_) => widest,
            Reference::LowestAddress(_) => 1,
        })
        .sum::<usize>();
    for (router, entries) in ROUTERS.iter().zip(&builder.entries) {
        let bound = entries.len()
            + if *router == Router::Variant {
                symbolic
            } else {
                0
            };
        assert!(
            bound <= MAX_ROUTE_ENTRIES_PER_ROUTER,
            "{configuration} {router:?}"
        );
    }
    (builder.entries, symbols)
}

pub(super) fn generate() -> Vec<u32> {
    let mut keys: [Interned<Key>; 5] = std::array::from_fn(|_| Interned::default());
    let mut masks: [Vec<u128>; 5] = std::array::from_fn(|_| Vec::new());
    let mut patterns = Interned::<Wires>::default();
    let mut orders = Interned::<Vec<u8>>::default();
    let mut mask_orders = Vec::new();
    for key in 0..2 * MASKS {
        let configuration = Configuration::from_mask((key % MASKS) as u16).unwrap();
        let straddle_load = configuration.zicclsm() && key >= MASKS;
        let variants: Vec<_> = configuration.variants().collect();
        let (entries, symbols) = build(configuration, straddle_load);
        let mut parity = BTreeMap::<(usize, usize, Reference), bool>::new();
        for (reference, column, h) in symbols.wires {
            *parity.entry((h, column, reference)).or_default() ^= true;
        }
        let mut symbolic = BTreeMap::<usize, Wires>::new();
        for ((h, column, reference), _) in parity.into_iter().filter(|(_, odd)| *odd) {
            symbolic.entry(h).or_default().push((column, reference));
        }
        for (i, (router, entries)) in ROUTERS.iter().zip(entries).enumerate() {
            let mut groups = BTreeMap::<usize, Vec<(usize, usize)>>::new();
            for entry in cancel_even_runs(entries) {
                groups
                    .entry(entry.selector)
                    .or_default()
                    .push((entry.column, entry.source));
            }
            if *router == Router::Variant {
                for h in symbolic.keys() {
                    let _ = groups.entry(*h).or_default();
                }
            }
            for (h, fixed) in groups {
                let (meaning, pattern) = match router {
                    Router::Variant => (
                        variants[h].index(),
                        symbolic.get(&h).map(|wires| patterns.get(wires.clone())),
                    ),
                    _ => (h, None),
                };
                let id = keys[i].get((meaning, fixed, pattern));
                masks[i].resize(keys[i].values.len(), 0);
                masks[i][id] |= 1 << key;
            }
        }
        mask_orders.push(orders.get(symbols.ram_order) as u32);
    }
    let mut sections: Vec<Vec<u32>> = keys
        .iter()
        .map(|keys| {
            let mut entries = Vec::new();
            for (id, (_, fixed, _)) in keys.values.iter().enumerate() {
                entries.extend(fixed.iter().map(|&(column, source)| RouteEntry {
                    column,
                    source,
                    selector: id,
                }));
            }
            RouteRuns::new(&entries).unwrap().words.into_owned()
        })
        .collect();
    for (keys, masks) in keys.iter().zip(&masks) {
        let mut records = Vec::new();
        for ((meaning, _, pattern), masks) in keys.values.iter().zip(masks) {
            let pattern = pattern.map_or(NO_PATTERN, |pattern| pattern as u32);
            assert!(*meaning < usize::from(INACTIVE) && pattern <= NO_PATTERN);
            records.extend([
                *meaning as u32 | pattern << 16,
                *masks as u32,
                (*masks >> 32) as u32,
                (*masks >> 64) as u32,
                (*masks >> 96) as u32,
            ]);
        }
        sections.push(records);
    }
    let (offsets, pairs) = lists(&patterns.values, |&(column, reference)| {
        assert!(column < 1 << 16);
        column as u32 | reference.code() << 16
    });
    sections.extend([offsets, pairs]);
    let (offsets, bits) = lists(&orders.values, |bit| u32::from(*bit));
    sections.extend([offsets, bits, mask_orders]);
    assert_eq!(sections.len(), SECTIONS);
    sections
        .into_iter()
        .flat_map(|section| std::iter::once(section.len() as u32).chain(section))
        .collect()
}

/// Offsets and concatenated words of `lists`.
fn lists<T>(lists: &[Vec<T>], word: impl Fn(&T) -> u32) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0];
    let mut words = Vec::new();
    for list in lists {
        words.extend(list.iter().map(&word));
        offsets.push(words.len() as u32);
    }
    (offsets, words)
}

#[test]
fn lane_route_templates_are_fresh() {
    assert!(
        lane_routes_fresh(),
        "lane_routes.bin is stale; regenerate it with `write_lane_route_templates`"
    );
}

#[cfg(any(test, feature = "fixture-generation"))]
pub fn lane_routes_fresh() -> bool {
    generate() == WORDS
}

pub fn lane_route_bytes() -> Vec<u8> {
    generate().into_iter().flat_map(u32::to_le_bytes).collect()
}

#[test]
#[ignore = "writes lane_routes.bin; select it with nextest --run-ignored only"]
fn write_lane_route_templates() {
    let bytes = lane_route_bytes();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/public/routes/lane_routes.bin"
    );
    std::fs::write(path, bytes).unwrap();
}
