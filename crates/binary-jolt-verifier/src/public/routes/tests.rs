#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests use valid layouts and in-range table indices"
)]

use super::lane::{LaneWeights, COLUMN_VARIABLES, ROW_VARIABLES};
use super::template::WORDS;
use super::*;
use binary_jolt_arith::column::CONTROL_RESIDUAL;
use binary_jolt_arith::decode::CrossingControl;
use binary_jolt_arith::straddle::crossing_digits;
use binary_jolt_arith::{lane_entry, MAX_LOG_K_RAM, MIN_LOG_K_RAM};
use jolt_field::{One, Zero, F128};

#[test]
fn route_entry_cap_rejects_before_vector_growth() {
    let layout = Layout::new(8, 12, 0).unwrap();
    let mut builder = Builder::new(&layout, false);
    builder
        .toggle_with_cap(Router::Variant, 1, 2, 3, 1)
        .unwrap();
    let before = builder.entries[Router::Variant.index()].clone();
    let capacity = builder.entries[Router::Variant.index()].capacity();
    assert_eq!(
        builder.toggle_with_cap(Router::Variant, 4, 5, 6, 1),
        Err(PointsError::TableIndex {
            index: 1,
            entries: 1
        })
    );
    assert_eq!(builder.entries[Router::Variant.index()], before);
    assert_eq!(
        builder.entries[Router::Variant.index()].capacity(),
        capacity
    );
    builder.toggle_with_cap(Router::Shift, 4, 5, 6, 1).unwrap();
}

fn element(seed: &mut u128) -> F128 {
    *seed = seed
        .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645)
        .wrapping_add(0x5851_f42d_4c95_7f2d_1405_7b7e_f767_814f);
    F128::from_raw(*seed ^ (*seed >> 61))
}

/// The tensor at `x` against explicit column weights.
fn sparse_weight_for(
    entries: &[RouteEntry],
    router: Router,
    column: impl Fn(usize) -> F128,
    x: &[F128],
    configuration: Configuration,
) -> F128 {
    let restricted = restriction_for(router, x, configuration).unwrap();
    let (source, selector) = restricted.split_at(source_slots_for(router, configuration).len());
    let sum: F128 = entries
        .iter()
        .map(|e| {
            column(e.column)
                * points::eq_index(source, e.source).unwrap()
                * points::eq_index(selector, e.selector).unwrap()
        })
        .fold(F128::zero(), |sum, term| sum + term);
    idle_slots_for(router, configuration)
        .iter()
        .fold(sum, |sum, slot| sum * (F128::one() + x[*slot]))
}

#[test]
fn lane_runs_evaluate_the_lane_column_weights() {
    let mut seed = 11;
    let high = 0x1234_5678_9abc_def0;
    for (configuration, log_K_bytecode, log_K_ram, lowest_address) in [
        (Configuration::RV64I, 8, 12, 0),
        (Configuration::RV64I, 16, 30, high),
        (Configuration::RV64I, 24, 24, 0),
        (Configuration::ALL_ON, 16, 30, high),
    ] {
        let layout = Layout::new_with_configuration(
            log_K_bytecode,
            log_K_ram,
            lowest_address,
            configuration,
        )
        .unwrap();
        let routes = RouteTensors::lane(&layout, false).unwrap();
        let sparse = Builder::new(&layout, false).routes().unwrap();
        let rho_1: Vec<_> = (0..ROW_VARIABLES).map(|_| element(&mut seed)).collect();
        let weights = LaneWeights::new(&rho_1, element(&mut seed), element(&mut seed)).unwrap();
        let columns = weights.columns().unwrap();
        assert_eq!(columns.len(), 1 << COLUMN_VARIABLES);
        for (column, value) in columns.iter().enumerate() {
            assert_eq!(*value, weights.column(column).unwrap());
        }
        assert_eq!(
            weights.control_one().unwrap(),
            weights.column(CONTROL_RESIDUAL).unwrap()
        );
        for (router, entries) in ROUTERS.into_iter().zip(&sparse) {
            assert_eq!(&routes.entries(router).unwrap(), entries);
            for entry in entries {
                assert!(
                    lane_entry(entry.column).is_some(),
                    "{router:?} routes to unrouted lane column {}",
                    entry.column
                );
            }
        }
        for _ in 0..2 {
            let x: Vec<_> = (0..SHORT_VARIABLES).map(|_| element(&mut seed)).collect();
            let tables = weights.tables(&x).unwrap();
            for (router, entries) in ROUTERS.into_iter().zip(&sparse) {
                assert_eq!(
                    routes.weight(router, &tables, &x).unwrap(),
                    sparse_weight_for(entries, router, |c| columns[c], &x, configuration),
                    "{configuration} {router:?}"
                );
            }
        }
    }
}

#[test]
fn a_truncated_run_stream_fails_closed() {
    let layout = Layout::new(8, 12, 0).unwrap();
    let mut routes = RouteTensors::lane(&layout, false).unwrap();
    let mut seed = 3;
    let w: Vec<_> = (0..ROW_VARIABLES).map(|_| element(&mut seed)).collect();
    let x: Vec<_> = (0..SHORT_VARIABLES).map(|_| element(&mut seed)).collect();
    let weights = LaneWeights::new(&w, element(&mut seed), element(&mut seed)).unwrap();
    let tables = weights.tables(&x).unwrap();
    assert!(routes.weight(Router::Variant, &tables, &x).is_ok());
    let words = routes.routers[0].words.len();
    let _ = routes.routers[0].words.to_mut().pop();
    let truncated = PointsError::TableIndex {
        index: words - 1,
        entries: words - 1,
    };
    assert_eq!(
        routes.weight(Router::Variant, &tables, &x),
        Err(truncated.clone())
    );
    assert_eq!(routes.entries(Router::Variant), Err(truncated));
}

#[test]
fn derived_slots_equal_the_frozen_short_space() {
    type Slots = &'static [usize];
    assert_eq!(SHORT_VARIABLES, 17);
    let frozen: [(Router, Slots, Slots, Slots); 5] = [
        (
            Router::Variant,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[10, 11, 12, 13, 14, 15],
            &[16],
        ),
        (
            Router::Shift,
            &[0, 1, 2, 3, 4, 5],
            &[6, 7, 8, 9, 10, 11, 12, 13, 14],
            &[15, 16],
        ),
        (
            Router::Memory,
            &[0, 1, 2, 3, 4, 5, 9],
            &[6, 7, 8, 11, 12, 13, 14],
            &[10, 15, 16],
        ),
        (
            Router::Compare,
            &[0, 1, 2, 3, 4, 5, 12, 13],
            &[6, 7, 8, 9, 10, 11, 14, 15, 16],
            &[],
        ),
        (
            Router::Branch,
            &[0, 1, 2, 3, 4, 5, 6],
            &[],
            &[7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        ),
    ];
    for configuration in Configuration::ALL {
        for (router, sources, selectors, idle) in frozen {
            let (sources, selectors, idle) = if router == Router::Memory && configuration.zicclsm()
            {
                (&[0, 1, 2, 3, 4, 5, 9, 10][..], selectors, &[15, 16][..])
            } else {
                (sources, selectors, idle)
            };
            assert_eq!(
                source_slots_for(router, configuration),
                sources,
                "{configuration} {router:?} sources"
            );
            assert_eq!(
                selector_slots_for(router, configuration),
                selectors,
                "{configuration} {router:?} selectors"
            );
            assert_eq!(
                idle_slots_for(router, configuration),
                idle,
                "{configuration} {router:?} idle"
            );
        }
    }
}

/// `Bits` column `y` is Variant source `512 + y`, the constant is 768, and
/// the retired capture sources are absent in every configuration and layout.
// keep: (c) Zicclsm control bit 3 wires count sources and the crossing digits of every access
#[test]
fn variant_sources_are_fixed_across_configurations() {
    for mask in 0..64 {
        let configuration = Configuration::from_mask(mask).unwrap();
        if configuration.zicclsm() {
            for variant in configuration.variants() {
                let line = variant.line_for(configuration);
                for wire in line.control.iter().flat_map(|term| term.wires()) {
                    assert!(
                        !matches!(wire.out, 3 | 4),
                        "{configuration} {variant:?} uses reserved control bit {}",
                        wire.out
                    );
                }
            }
        }
        for log_K_ram in [MIN_LOG_K_RAM, MAX_LOG_K_RAM] {
            let layout = Layout::new_with_configuration(8, log_K_ram, 0, configuration).unwrap();
            let list = source_list(Router::Variant, &layout, false);
            let committed = list.committed.clone().unwrap();
            assert_eq!(list.words.len(), 9);
            assert_eq!(list.word_index(SourceWord::Inc), Some(8));
            assert_eq!(list.committed_source(layout.keys_differ()), Ok(592));
            assert_eq!(list.committed_source(committed.start), Ok(512 + 64));
            assert!(VARIANT_BITS_SOURCE + committed.end <= VARIANT_ONE_SOURCE);
            assert_eq!(list.one_source(), Ok(768));
            let captures =
                [SourceWord::PrevAddress, SourceWord::PrevFT2].map(|word| list.word_index(word));
            assert_eq!(captures, [None, None], "{configuration}");
            let routes = RouteTensors::lane(&layout, false).unwrap();
            let entries = routes.entries(Router::Variant).unwrap();
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.source == 592 && (64..128).contains(&entry.column)),
                "{configuration}: no route reads KeysDiffer"
            );
            assert!(entries.iter().all(|entry| {
                entry.source <= VARIANT_ONE_SOURCE
                    || (configuration.zicclsm() && VARIANT_COUNT_SOURCES.contains(&entry.source))
            }));
            if configuration.zicclsm() {
                let control_start = CONTROL_RESIDUAL;
                let cross = control_start + CrossingControl::BIT;
                let mut control = vec![Vec::new(); configuration.variants().count()];
                for entry in entries {
                    assert_ne!(entry.column, control_start + 4);
                    if entry.column == cross {
                        control[entry.selector].push(entry.source);
                    }
                }
                let [pos, _] = layout.pos_ra();
                for (variant, sources) in configuration.variants().zip(control) {
                    let mut expected = VARIANT_COUNT_SOURCES.to_vec();
                    if let Some(access) = variant.line_for(configuration).access {
                        expected.extend(crossing_digits(access.width).map(|digit| {
                            VARIANT_BITS_SOURCE + usize::from(pos.start()) + usize::from(digit) - 1
                        }));
                    }
                    expected.sort_unstable();
                    assert_eq!(sources, expected, "{configuration} {variant:?}");
                }
            } else {
                assert!(configuration
                    .variants()
                    .all(|variant| variant.line_for(configuration).crossing_control.is_none()));
            }
        }
    }
    let mut x = vec![F128::zero(); SHORT_VARIABLES];
    let words = word_slots_for(Router::Variant, Configuration::ALL_ON);
    for (slot, bit) in words.clone().zip([1, 0, 1, 1]) {
        x[slot] = if bit == 1 { F128::one() } else { F128::zero() };
    }
    assert_eq!(capture_weights(&x, Configuration::ALL_ON), Ok(None));
}

#[test]
fn route_entries_cancel_even_multiplicities_in_canonical_order() {
    let a = RouteEntry {
        column: 0,
        source: 0,
        selector: 1,
    };
    let b = RouteEntry {
        column: 0,
        source: 1,
        selector: 0,
    };
    let c = RouteEntry {
        column: 1,
        source: 0,
        selector: 0,
    };
    let d = RouteEntry {
        column: 1,
        source: 0,
        selector: 1,
    };
    assert_eq!(cancel_even_runs(vec![c, a, b, a, d, c, c, d]), vec![b, c]);
    assert_eq!(cancel_even_runs(vec![]), [] as [RouteEntry; 0]);
    assert_eq!(cancel_even_runs(vec![a, a]), [] as [RouteEntry; 0]);
}

#[test]
fn lane_templates_substitute_every_layout_parameter() {
    let mut rejected = 0;
    for mask in 0..64 {
        let configuration = Configuration::from_mask(mask).unwrap();
        let canonical = Layout::new_with_configuration(8, 12, 0, configuration).unwrap();
        let layouts = if [0, 1, 63].contains(&mask) {
            lane_template_layouts(configuration).unwrap()
        } else {
            vec![canonical]
        };
        for layout in layouts {
            for straddle_load in [false, true]
                .into_iter()
                .take(1 + usize::from(configuration.zicclsm()))
            {
                let check = check_lane_template(&layout, straddle_load);
                assert!(check.is_ok(), "{layout:?} {straddle_load}: {check:?}");
                rejected += usize::from(matches!(check, Ok(LaneTemplateCheck::Rejected(_))));
            }
        }
    }
    assert!(
        rejected > 0,
        "no layout reaches a RAM indicator past the first sheet"
    );
}

#[test]
fn lane_template_words_decode_little_endian_on_every_host() {
    assert_eq!(
        template::decode::<2>(&[1, 2, 3, 4, 0, 0, 0, 0x80]),
        [0x0403_0201, 0x8000_0000]
    );
}

#[test]
fn a_malformed_lane_template_fails_closed() {
    let words = WORDS.to_vec();
    assert!(Template::parse(&words).is_ok());
    let truncated = &words[..words.len() - 1];
    assert!(matches!(
        Template::parse(truncated),
        Err(PointsError::TableIndex { .. })
    ));
    let mut trailing = words.clone();
    trailing.push(0);
    assert_eq!(
        Template::parse(&trailing).err(),
        Some(PointsError::TableIndex {
            index: words.len(),
            entries: words.len() + 1
        })
    );
}

/// The asset's sections, and the words that rejoin them.
fn sections(words: &[u32]) -> Vec<Vec<u32>> {
    let mut rest = words;
    let mut sections = Vec::new();
    while let Some((&len, tail)) = rest.split_first() {
        let (body, tail) = tail.split_at(len as usize);
        sections.push(body.to_vec());
        rest = tail;
    }
    sections
}
fn join(sections: &[Vec<u32>]) -> Vec<u32> {
    sections
        .iter()
        .flat_map(|section| std::iter::once(section.len() as u32).chain(section.iter().copied()))
        .collect()
}

#[test]
fn an_inconsistent_ram_order_fails_the_template() {
    const ORDER_OFFSETS: usize = 2 * ROUTERS.len() + 2;
    let parts = sections(&WORDS);
    assert_eq!(join(&parts), WORDS);
    let order = parts[ORDER_OFFSETS + 2][0] as usize;
    let start = parts[ORDER_OFFSETS][order] as usize;
    let end = parts[ORDER_OFFSETS][order + 1] as usize;
    assert!(end - start >= 2);

    let mut duplicated = parts.clone();
    let second = duplicated[ORDER_OFFSETS + 1][start + 1];
    duplicated[ORDER_OFFSETS + 1][start] = second;
    assert_eq!(
        Template::parse(&join(&duplicated)).err(),
        Some(PointsError::RamOrderDuplicate {
            mask: 0,
            bit: second as usize
        })
    );

    let mut missing = parts;
    let last = missing[ORDER_OFFSETS + 1].remove(end - 1);
    for offset in &mut missing[ORDER_OFFSETS][order + 1..] {
        *offset -= 1;
    }
    assert_eq!(
        Template::parse(&join(&missing)).err(),
        Some(PointsError::RamOrderMissing {
            mask: 0,
            bit: last as usize
        })
    );
}
