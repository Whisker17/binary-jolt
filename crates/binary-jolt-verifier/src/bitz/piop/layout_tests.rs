use super::*;
use crate::bitz::plan::{plan, BitzVersion, IntegerShape, Rectangle as PlanRectangle};
use serde_json::Value;
use std::collections::BTreeMap;

fn last_live_vector() -> Value {
    let vectors: Vec<Value> =
        serde_json::from_str(include_str!("../plan/layout_tests/vectors.json")).unwrap();
    vectors
        .into_iter()
        .find(|vector| vector["name"] == "last_live")
        .unwrap()
}

#[derive(Deserialize)]
pub(crate) struct ReferenceRectangle {
    pub cls: CatalogClass,
    pub offset: u64,
    pub first: u64,
    pub height: usize,
    pub width: usize,
}

/// The Python reference's rectangles for 11 MUL, 11 MULHU and 1 DIVU records.
pub(crate) fn last_live_reference() -> Vec<ReferenceRectangle> {
    serde_json::from_value(last_live_vector()["candidates"][0]["rectangles"].clone()).unwrap()
}

pub(crate) fn last_live_fixture() -> (RecordCounts, IntegerLayout) {
    let (counts, layout) = last_live_plan_fixture();
    (counts, IntegerLayout::from_plan(&counts, &layout).unwrap())
}

fn last_live_plan_fixture() -> (RecordCounts, Layout) {
    let vector = last_live_vector();
    let population: BTreeMap<CatalogClass, u64> =
        serde_json::from_value(vector["counts"].clone()).unwrap();
    let counts = MOpcode::ALL.map(|opcode| {
        population
            .get(&CatalogClass::of_opcode(opcode))
            .copied()
            .unwrap_or(0)
    });
    let candidate = &vector["candidates"][0];
    let layout = Layout {
        log_N: candidate["log_n"].as_u64().unwrap() as u8,
        rectangles: candidate["rectangles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|rectangle| PlanRectangle {
                class: serde_json::from_value(rectangle["cls"].clone()).unwrap(),
                part: serde_json::from_value(rectangle["part"].clone()).unwrap(),
                size: rectangle["size"].as_u64().unwrap(),
                offset: rectangle["offset"].as_u64().unwrap(),
            })
            .collect(),
    };
    (counts, layout)
}

// keep: (e) Layout validation rejects overlapping rectangles
#[test]
fn overlapping_rectangles_are_rejected() {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::MULHU as usize] = 5;
    let first = PlanRectangle {
        class: CatalogClass::Mulhu,
        part: Part::Whole,
        size: 1 << 10,
        offset: 0,
    };
    let duplicate = first;
    let layout = Layout {
        log_N: 12,
        rectangles: vec![first, duplicate],
    };
    assert_eq!(
        IntegerLayout::from_plan(&counts, &layout),
        Err(LayoutError::Overlap)
    );
}

// keep: (e) Layout validation rejects a class without columns
#[test]
fn uncovered_class_columns_are_rejected() {
    let (counts, mut layout) = last_live_plan_fixture();
    let last = layout.rectangles.pop().unwrap();
    assert_eq!(last.class, CatalogClass::Mulhu);
    layout.log_N -= 1;
    assert_eq!(
        IntegerLayout::from_plan(&counts, &layout),
        Err(LayoutError::Uncovered)
    );
}

// keep: (e) Layout validation rejects partial-height rectangles
#[test]
fn partial_height_rectangles_are_rejected() {
    let (mut counts, layout) = last_live_plan_fixture();
    counts[MOpcode::MULHU as usize] = 17;
    assert_eq!(
        IntegerLayout::from_plan(&counts, &layout),
        Err(LayoutError::Geometry(CatalogClass::Mulhu))
    );

    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::DIVU as usize] = 5;
    let prefix = PlanRectangle {
        class: CatalogClass::Divu,
        part: Part::Whole,
        size: 1 << 11,
        offset: 0,
    };
    let tail = PlanRectangle {
        size: 1 << 9,
        offset: prefix.size,
        ..prefix
    };
    let layout = Layout {
        log_N: 12,
        rectangles: vec![prefix, tail],
    };
    assert_eq!(
        IntegerLayout::from_plan(&counts, &layout),
        Err(LayoutError::Geometry(CatalogClass::Divu))
    );
}

// keep: (e) Shared rows reject inconsistent cube geometry and counts
#[test]
fn shared_rows_require_the_exact_cube_and_checked_counts() {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::MUL as usize] = 5;
    counts[MOpcode::DIV as usize] = 6;
    let layout = IntegerLayout::from_shared(&counts, 4, 9).unwrap();
    assert_eq!(layout.log_bits(), 13);
    assert_eq!(layout.shared_width(), Some(9));
    let intervals: Vec<_> = layout
        .shared_record_ranges()
        .map(|(local_start, block)| {
            (
                local_start,
                block.opcode().unwrap(),
                block.offset,
                block.records,
            )
        })
        .collect();
    assert_eq!(
        intervals,
        [
            (0, MOpcode::MUL, 0, 4),
            (0, MOpcode::DIV, 4, 4),
            (4, MOpcode::DIV, 8, 2),
            (4, MOpcode::MUL, 10, 1),
        ]
    );
    assert_eq!(
        IntegerLayout::from_shared(&counts, 3, 9),
        Err(LayoutError::Uncovered)
    );
    assert_eq!(
        IntegerLayout::from_shared(&counts, 4, 8),
        Err(LayoutError::Uncovered)
    );
    assert_eq!(
        IntegerLayout::from_shared(&counts, 5, 9),
        Err(LayoutError::Uncovered)
    );
    counts[MOpcode::MULW as usize] = u64::MAX;
    assert_eq!(
        IntegerLayout::from_shared(&counts, 4, 9),
        Err(LayoutError::TooLarge)
    );
}

// keep: (e) Tile iteration rejects uncovered rows and overflow
#[test]
fn live_tiles_cover_only_the_checked_interval() {
    let block = Block {
        kind: ClassKind::M(MOpcode::DIV),
        records: 6,
        log_capacity: 3,
        offset: 3,
    };
    let tiles = block
        .live_tiles(4)
        .unwrap()
        .map(|tile| (tile.offset, tile.records, tile.log_capacity))
        .collect::<Vec<_>>();
    assert_eq!(tiles, [(3, 1, 0), (4, 4, 2), (8, 1, 0)]);
    assert!(matches!(block.live_tiles(3), Err(LayoutError::Uncovered)));
    let overflow = Block {
        offset: u64::MAX,
        ..block
    };
    assert!(matches!(overflow.live_tiles(4), Err(LayoutError::TooLarge)));
}

/// Three MUL, two DIV and four MULW records have equal 512-bit pieces (and DIV cannot widen
/// inside `2^11`). P1 puts MUL before DIV before MULW, as in [`MOpcode::ALL`].
// keep: (d) Equal-area rectangles follow the P1 tie order
#[test]
fn equal_area_rectangles_follow_the_catalog_order() {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::MUL as usize] = 3;
    counts[MOpcode::DIV as usize] = 2;
    counts[MOpcode::MULW as usize] = 4;
    let layout = IntegerLayout::new(&counts).unwrap();

    let opcode = |rectangle: &Rectangle| layout.blocks()[rectangle.block].opcode().unwrap();
    let placed: Vec<_> = layout
        .rectangles()
        .iter()
        .map(|rectangle| {
            (
                opcode(rectangle),
                rectangle.first_bit,
                rectangle.log_width,
                rectangle.log_size,
                rectangle.offset,
            )
        })
        .collect();
    assert_eq!(
        placed,
        [
            (MOpcode::MUL, 0, 8, 9, 0),
            (MOpcode::DIV, 0, 8, 9, 512),
            (MOpcode::MULW, 0, 7, 9, 1024),
            (MOpcode::MUL, 0, 8, 8, 1536),
            (MOpcode::DIV, 256, 1, 2, 1792),
        ]
    );
    assert_eq!((layout.log_slots(), layout.log_bits()), (4, 11));
    let blocks: Vec<_> = layout
        .blocks()
        .iter()
        .map(|block| (block.opcode().unwrap(), block.offset))
        .collect();
    assert_eq!(
        blocks,
        [
            (MOpcode::MULW, 0),
            (MOpcode::MUL, 4),
            (MOpcode::DIV, 6),
            (MOpcode::MUL, 8),
        ]
    );

    let mut catalog = [0; CatalogClass::COUNT];
    catalog[CatalogClass::Mul as usize] = 3;
    catalog[CatalogClass::Div as usize] = 2;
    catalog[CatalogClass::Mulw as usize] = 4;
    let shape = IntegerShape {
        counts: catalog,
        log_T: 20,
    };
    let planned = plan(&shape, &BitzVersion::DEFAULT).unwrap().unwrap().layout;
    assert_eq!(usize::from(planned.log_N), layout.log_bits());
    let planned: Vec<_> = planned
        .rectangles
        .iter()
        .map(|rectangle| (rectangle.class, rectangle.size, rectangle.offset))
        .collect();
    let ours: Vec<_> = layout
        .rectangles()
        .iter()
        .map(|rectangle| {
            (
                CatalogClass::of_opcode(opcode(rectangle)),
                1u64 << rectangle.log_size,
                rectangle.offset,
            )
        })
        .collect();
    assert_eq!(ours, planned);
}

/// A split class's rectangles cover its bits from bit 0 in decreasing
/// width: DIV's `b = 258 = 256 + 2` splits into bits `0..256` and
/// `256..258`.
// keep: (d) Split rectangles follow the P1 bit order
#[test]
fn split_rectangles_cover_the_class_bits_in_order() {
    let width = MOpcode::DIV.class().logical_bits();
    assert_eq!(columns_for_width(width, Part::Bit(8)), Some((0, 8)));
    assert_eq!(columns_for_width(width, Part::Bit(1)), Some((256, 1)));
    assert_eq!(columns_for_width(width, Part::Bit(0)), None);
    assert_eq!(columns_for_width(width, Part::Whole), Some((0, 9)));
}

// keep: (c) Packed slot bases and grouped products agree with the independent planner.
#[test]
fn capacity_spans_share_bit_factors_and_rebind_local_prefixes() {
    use crate::bitz::piop::RectanglePlan;
    use crate::bitz::plan::plan_bigint_records;
    let mut m = RecordCounts::default();
    m[MOpcode::MUL as usize] = 1;
    let mut big = BigintCounts::default();
    big[0] = 3;
    let plan = plan_bigint_records(&m, &big, 10).unwrap().unwrap();
    assert_eq!((plan.log_records, plan.fq_multiplications), (2, 258));
    let mut layout = IntegerLayout::from_bigint_plan(&m, &big, &plan.layout).unwrap();
    assert_eq!(
        layout
            .blocks()
            .iter()
            .enumerate()
            .map(|(i, b)| (b.kind.is_bigint(), b.offset, layout.rank_start(i)))
            .collect::<Vec<_>>(),
        [(true, 0, 0), (false, 2, 0), (true, 3, 2)]
    );
    big[0] = 4;
    assert_eq!(
        layout.bind_bigint_counts(&m, &big),
        Err(LayoutError::Uncovered)
    );
    big[0] = 0;
    layout.bind_bigint_counts(&m, &big).unwrap();
    assert_eq!(layout.bigint().unwrap().1.log_capacity, 2);
    assert!(layout
        .blocks()
        .iter()
        .filter(|b| b.kind.is_bigint())
        .all(|b| b.records == 0));
    big[0] = 511;
    let plan = plan_bigint_records(&RecordCounts::default(), &big, 10)
        .unwrap()
        .unwrap();
    assert_eq!(plan.fq_multiplications, 456);
    assert_eq!(plan.layout.rectangles.len(), 9);
    let layout = IntegerLayout::new_bigint(511).unwrap();
    let costs = layout.rectangles().iter().map(|piece| {
        let kind = layout.blocks()[piece.block].kind;
        let cost = RectanglePlan::of(kind, piece.first_bit, piece.log_width)
            .unwrap()
            .multiplications();
        (cost, layout.rank_start(piece.block))
    });
    assert_eq!(costs.clone().map(|(cost, _)| cost).sum::<usize>(), 1620);
    assert_eq!(
        costs
            .filter(|&(_, first)| first == 0)
            .map(|(cost, _)| cost)
            .sum::<usize>(),
        180
    );
}
