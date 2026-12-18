use super::{InnerFoldError, InnerFoldRecipe, INNER_DESCRIPTOR_BYTES, INNER_HISTOGRAMS};
use crate::router::shape::{
    BitEntry, RouteEntry, RouterShape, RouterShapeRequest, SelectorFactor, WordSource,
};
use crate::source::layout::TraceLayout;
use crate::source::TraceDecodePlan;
use binary_jolt_arith::{Addon, Configuration, Layout};

/// Canonical five shapes, with Zicclsm increment when requested and optional Variant bit words.
fn shapes(trace: &TraceLayout, zicclsm: bool, bits: Vec<WordSource>) -> Vec<RouterShape> {
    let mut variant = vec![
        WordSource::Trace(0),
        WordSource::Trace(1),
        WordSource::Trace(2),
        WordSource::Bytecode(0),
        WordSource::Bytecode(1),
        WordSource::Bytecode(2),
        WordSource::Bytecode(3),
        WordSource::Trace(4),
        WordSource::Trace(5),
    ];
    variant.extend(bits);
    let mut memory = vec![WordSource::Trace(3), WordSource::Trace(1)];
    if zicclsm {
        memory.extend([WordSource::Trace(TraceLayout::inc_word()), WordSource::Zero]);
    }
    variant.resize(16, WordSource::Zero);
    let source_lists = [
        variant,
        vec![WordSource::Trace(0)],
        memory,
        vec![
            WordSource::Trace(0),
            WordSource::Trace(1),
            WordSource::Bytecode(0),
            WordSource::Bits(vec![BitEntry::One]),
        ],
        vec![
            WordSource::Bytecode(TraceLayout::fall_through_pc()),
            WordSource::Bytecode(TraceLayout::pc_plus_imm()),
        ],
    ];
    let factors = [
        vec![(trace.variant(), (10..16).collect())],
        vec![
            (trace.pos(0).unwrap(), (6..9).collect()),
            (trace.pos(1).unwrap(), (9..12).collect()),
            (trace.shift_kind(), (12..15).collect()),
        ],
        vec![
            (trace.pos(0).unwrap(), (6..9).collect()),
            (trace.access_kind(), (11..15).collect()),
        ],
        vec![
            (trace.pos(0).unwrap(), (6..9).collect()),
            (trace.pos(1).unwrap(), (9..12).collect()),
            (trace.key_kind(), (14..17).collect()),
        ],
        vec![(trace.branch(), vec![]), (trace.should_branch(), vec![])],
    ];
    let memory_slots = if zicclsm { vec![9, 10] } else { vec![9] };
    let word_slots = [
        vec![6, 7, 8, 9],
        vec![],
        memory_slots,
        vec![12, 13],
        vec![6],
    ];
    source_lists
        .into_iter()
        .zip(factors)
        .zip(word_slots)
        .enumerate()
        .map(|(index, ((sources, factors), word_slots))| {
            RouterShape::new(RouterShapeRequest {
                slots: 17,
                sources,
                factors: factors
                    .into_iter()
                    .map(|(column, slots)| SelectorFactor { column, slots })
                    .collect(),
                word_slots,
                log_outputs: trace.layout().witness_columns().ilog2() as usize,
                route: if index == 0 {
                    vec![RouteEntry {
                        column: 16,
                        source: 1,
                        selector: 1,
                    }]
                } else {
                    vec![]
                },
            })
            .unwrap()
        })
        .collect()
}

#[test]
fn frozen_fixed20_capacity_and_route_definition() {
    let trace = TraceLayout::new(&Layout::new(20, 20, 0).unwrap());
    let shapes = shapes(&trace, false, Vec::new());
    let recipe = InnerFoldRecipe::new(&trace, &shapes, 1024).unwrap();
    let mut bulk = None;
    let mut fold_cells = 0;
    for log_t in [22, 25, 26] {
        let cycles = 1usize << log_t;
        let capacity = recipe.capacity(cycles, 1 << 20).unwrap();
        assert!(capacity.scratch_bytes <= 256 << 20);
        assert_eq!(
            capacity.scratch_bytes,
            capacity.cycle_bytes
                + capacity.row_weight_bytes
                + capacity.row_bucket_bytes
                + capacity.equality_bytes
                + capacity.direct_bytes
                + capacity.bytecode_marginal_bytes
                + capacity.pair_bytes
                + capacity.control_reply_bytes
        );
        let streams = 16 * (capacity.shards + 1);
        assert!(capacity.padded_cycle_cells >= capacity.cycle_cells);
        assert!(capacity.padded_rows >= capacity.rows);
        assert!(capacity.cycle_bytes >= streams * capacity.padded_cycle_cells);
        assert!(capacity.row_weight_bytes >= streams * capacity.padded_rows);
        assert!(capacity.row_bucket_bytes >= streams * capacity.row_bucket_cells);
        assert!(capacity.equality_cells >= 2 << (log_t / 2));
        assert!(capacity.equality_bytes >= 16 * capacity.equality_cells);
        assert!(capacity.direct_bytes >= 16 * capacity.direct_cells);
        assert!(capacity.fold_bytes >= 16 * capacity.fold_cells);
        assert!(capacity.static_bytes >= INNER_DESCRIPTOR_BYTES);
        let without_equality = capacity.scratch_bytes - capacity.equality_bytes;
        assert_eq!(*bulk.get_or_insert(without_equality), without_equality);
        fold_cells = capacity.fold_cells;
    }
    // Compact Variant order is six source bits, four word bits, six
    // selector bits: source 1 and selector 1 address cell 1025.
    let nonzero: Vec<_> = recipe
        .route_matrix()
        .iter()
        .enumerate()
        .filter(|(_, mask)| **mask != 0)
        .map(|(index, mask)| (index, *mask))
        .collect();
    assert_eq!(nonzero, vec![(16 * (fold_cells / 64) + 1025 / 64, 2)]);
    assert!(
        recipe.descriptor()[recipe.descriptor_layout().used_bytes as usize..]
            .iter()
            .all(|byte| *byte == 0)
    );
}

/// The widest layout `Layout` admits, twelve bytecode and twelve RAM chunks,
/// with all 192 entries of the Variant router's three bit words drawn from its
/// committed columns: its histograms and decode columns reach their bounds and
/// its descriptor fits.
#[test]
fn widest_layout_fits_the_descriptor() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let layout = Layout::new_with_configuration(22, 26, 0, configuration)
        .unwrap()
        .with_read_address_counts(12, 12)
        .unwrap();
    let trace = TraceLayout::new(&layout);
    let mut committed = layout
        .variant_columns()
        .filter_map(|y| trace.committed(y))
        .cycle()
        .map(|(column, value)| BitEntry::Indicator { column, value });
    let bits = (0..3)
        .map(|_| WordSource::Bits(committed.by_ref().take(64).collect()))
        .collect();
    let recipe = InnerFoldRecipe::new(
        &trace,
        &shapes(&trace, true, bits),
        layout.witness_columns(),
    )
    .unwrap();
    assert_eq!(recipe.histogram_descriptors().len(), INNER_HISTOGRAMS);
    assert_eq!(
        recipe.decode_plan().columns.len(),
        TraceDecodePlan::MAX_COLUMNS
    );
    assert!(recipe.descriptor_layout().used_bytes as usize <= INNER_DESCRIPTOR_BYTES);
}

#[test]
fn shard_schedule_and_surface_are_checked_before_allocation() {
    let trace = TraceLayout::new(&Layout::new(20, 20, 0).unwrap());
    let shapes = shapes(&trace, false, Vec::new());
    let recipe = InnerFoldRecipe::new(&trace, &shapes, 1024).unwrap();
    for (cycles, shards) in [(2, 1), (256, 1), (512, 2), (1024, 4)] {
        assert_eq!(recipe.capacity(cycles, 1 << 20).unwrap().shards, shards);
    }
    for cycles in [0, 1, 3, 1 << 27] {
        assert!(matches!(
            recipe.capacity(cycles, 1 << 20),
            Err(InnerFoldError::Surface(_))
        ));
    }
    assert!(matches!(
        recipe.capacity(1024, 7),
        Err(InnerFoldError::Surface(_))
    ));
    assert!(matches!(
        InnerFoldRecipe::new(&trace, &shapes[..4], 1024),
        Err(InnerFoldError::Surface(_))
    ));
    let foreign = TraceLayout::new(&Layout::new(20, 16, 0).unwrap());
    assert!(!recipe.matches_layout(&foreign));
    assert!(recipe.matches_layout(&trace));
}

#[test]
fn zicclsm_layouts_yield_the_zicclsm_shape_table() {
    for configuration in [
        Configuration::RV64I.with(Addon::Zicclsm),
        Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
        Configuration::RV64I
            .with(Addon::Xgf128)
            .with(Addon::Zicclsm),
        Configuration::RV64I
            .with(Addon::Xgf128)
            .with(Addon::Xkeccak)
            .with(Addon::Zicclsm),
    ] {
        let trace =
            TraceLayout::new(&Layout::new_with_configuration(20, 20, 0, configuration).unwrap());
        let recipe = InnerFoldRecipe::new(&trace, &shapes(&trace, true, Vec::new()), 1024).unwrap();
        let counts: Vec<_> = recipe
            .shape_headers()
            .iter()
            .map(|h| (h[1], h[15]))
            .collect();
        assert_eq!(counts, [(64, 5), (512, 1), (128, 3), (512, 3), (1, 2)]);
        assert_eq!(recipe.word_descriptors().len(), 27);
        assert_eq!(recipe.carries_exit(), configuration.ap());
        let memory = recipe.shape_headers()[2][7] as usize;
        assert_eq!(
            recipe.word_descriptors()[memory + 2],
            [1, TraceLayout::inc_word() as u32, 0, 0]
        );
        for word in recipe.word_descriptors() {
            if matches!(word[0], 1 | 2) {
                assert_eq!(word[2..], [0, 0]);
            }
        }
        // Memory's fold doubles with its second word bit.
        let rv64i = TraceLayout::new(&Layout::new(20, 20, 0).unwrap());
        let base = InnerFoldRecipe::new(&rv64i, &shapes(&rv64i, false, Vec::new()), 1024).unwrap();
        assert_eq!(recipe.shape_headers()[2][6], 2 * base.shape_headers()[2][6]);
        assert!(!recipe.matches_layout(&rv64i));
        assert!(matches!(
            InnerFoldRecipe::new(&trace, &shapes(&trace, false, Vec::new()), 1024),
            Err(InnerFoldError::Surface(_))
        ));
        assert!(matches!(
            InnerFoldRecipe::new(&rv64i, &shapes(&rv64i, true, Vec::new()), 1024),
            Err(InnerFoldError::Surface(_))
        ));
    }
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let trace =
        TraceLayout::new(&Layout::new_with_configuration(20, 20, 0, configuration).unwrap());
    let recipe = InnerFoldRecipe::new(&trace, &shapes(&trace, true, Vec::new()), 1024).unwrap();
    for log_t in [22, 25, 26] {
        let capacity = recipe.capacity(1 << log_t, 1 << 20).unwrap();
        assert!(capacity.scratch_bytes <= 256 << 20, "{log_t}");
    }
}

#[test]
fn expansion_layouts_use_replay_words_and_additive_exit() {
    for configuration in [
        Configuration::RV64I.with(Addon::Zbc).with(Addon::Xkeccak),
        Configuration::RV64I.with(Addon::Xkeccak),
        Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak),
        Configuration::RV64I.with(Addon::Xgf128),
        Configuration::RV64I
            .with(Addon::Xgf128)
            .with(Addon::Xkeccak),
    ] {
        let trace =
            TraceLayout::new(&Layout::new_with_configuration(20, 20, 0, configuration).unwrap());
        let recipe =
            InnerFoldRecipe::new(&trace, &shapes(&trace, false, Vec::new()), 1024).unwrap();
        assert!(recipe.carries_exit());
        assert_eq!(recipe.word_descriptors().len(), 25);
        assert!(matches!(
            InnerFoldRecipe::new(&trace, &shapes(&trace, true, Vec::new()), 1024),
            Err(InnerFoldError::Surface(_))
        ));
    }
}

#[test]
fn b22_r26_t26_capacity_prices_bytecode_row_banks() {
    for configuration in [
        Configuration::RV64I.with(Addon::Zbc),
        Configuration::RV64I.with(Addon::M).with(Addon::Zbc),
        Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zbc)
            .with(Addon::Zicclsm),
        Configuration::RV64I,
        Configuration::RV64I.with(Addon::M),
        Configuration::RV64I.with(Addon::Zicclsm),
        Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
    ] {
        let trace =
            TraceLayout::new(&Layout::new_with_configuration(22, 26, 0, configuration).unwrap());
        let shapes = shapes(&trace, configuration.zicclsm(), Vec::new());
        let recipe = InnerFoldRecipe::new(&trace, &shapes, 1024).unwrap();
        assert_eq!(recipe.histogram_descriptors().len(), 10);
        assert!(recipe.descriptor_layout().used_bytes as usize <= INNER_DESCRIPTOR_BYTES);
        let capacity = recipe.capacity(1 << 26, 1 << 22).unwrap();
        assert_eq!(capacity.rows, 1 << 22);
        assert_eq!(capacity.row_weight_bytes, 16 * 5 * (1 << 22));
        assert!(capacity.scratch_bytes <= 496 << 20);
    }
}
