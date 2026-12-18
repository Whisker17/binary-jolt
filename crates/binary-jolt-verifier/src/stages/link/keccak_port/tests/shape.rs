use super::*;
use crate::stages::reduce::ports::{FamilyLowering, PointerSegment, PointerSegments};
use binary_jolt_arith::family::pointer::PointerError;
use binary_jolt_arith::family::segments::{Rect, Site};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration};

/// `L = 0` and `log K_ram = 32`, the widest RAM domain a layout admits.
fn wide_layout() -> Layout {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    Layout::new_with_configuration(8, 32, 0, configuration).unwrap()
}

fn keccak_f_lowering() -> FamilyLowering {
    FamilyLowering::new(&[PortCall::Keccak(KeccakCall::KeccakF)]).unwrap()
}

// keep: (a) the compact entries and exact committed record widths at m_K = 9
#[test]
fn keccak_port_shape_lists_compact_segments_and_record_widths_at_the_floor() {
    assert_eq!(
        KeccakPortShape::new(KeccakPartition::Sponge, 0, 22, &reference_layout()).unwrap(),
        None
    );
    let shape = reference_shape(1);
    assert_eq!(shape.record_bits(), 9);
    assert_eq!(reference_shape(512).record_bits(), 9);
    assert_eq!(reference_shape(513).record_bits(), 10);
    let first: Vec<_> = shape
        .segments()
        .map(|segment| shape.first_segment(segment).unwrap())
        .collect();
    assert_eq!(first, [0, 3, 8, 12, 16, 17]);
    assert_eq!(shape.first_segment(KeccakSegment::Base(3)), None);
    assert_eq!(
        shape.exponents(),
        [19, 18, 15, 15, 14, 12, 10, 9, 15, 12, 10, 9, 15, 12, 10, 9, 10, 19, 18, 15]
    );
    let short = KeccakPortShape::new(KeccakPartition::Short, 1, 22, &reference_layout())
        .unwrap()
        .unwrap();
    let width = |shape: &KeccakPortShape| {
        shape
            .exponents()
            .iter()
            .map(|&exponent| 1 << (exponent as usize - shape.record_bits()))
            .sum::<usize>()
    };
    assert_eq!([width(&short), width(&shape)], [2_190, 3_459]);
}

// keep: (c) the geometry keeps the allocator's placement of the literal input, equal exponents in descriptor order
#[test]
fn keccak_port_equal_size_blocks_keep_descriptor_order() {
    let exponents = [
        19, 18, 15, 15, 14, 12, 10, 9, 15, 12, 10, 9, 15, 12, 10, 9, 10, 19, 18, 15,
    ];
    let placement = Site::new(&reference_layout(), 22)
        .unwrap()
        .place(&exponents)
        .unwrap();
    let rects = placement.rects();
    for later in 0..exponents.len() {
        for earlier in 0..later {
            if exponents[earlier] == exponents[later] {
                let key = |rect: &Rect| (rect.row, rect.column);
                assert!(
                    key(&rects[earlier]) < key(&rects[later]),
                    "segments {earlier} and {later}"
                );
            }
        }
    }
    let shape = reference_shape(1);
    let family = shape
        .port_family(keccak_f_lowering(), reference_layout())
        .unwrap();
    let geometry = shape.port_geometry(family, rects).unwrap();
    assert_eq!(geometry.rects, rects);
}

// keep: (a) the bases cover a 32-bit RAM domain in the layout's eight 4-bit chunks
#[test]
fn keccak_port_shape_admits_a_32_bit_ram_domain() {
    let layout = wide_layout();
    let widths: Vec<_> = layout.ram_ra().iter().map(|chunk| chunk.bits()).collect();
    assert_eq!(widths, [4; 8]);
    let shape = KeccakPortShape::new(KeccakPartition::Sponge, 1, 22, &layout)
        .unwrap()
        .unwrap();
    assert_eq!(shape.base_widths(), [4; 8]);
    let block = |segment, columns| PointerSegment { segment, columns };
    assert_eq!(
        shape.base.segments(8),
        PointerSegments {
            chunks: vec![
                0..15,
                15..30,
                30..45,
                45..60,
                60..75,
                75..90,
                90..105,
                105..120
            ],
            blocks: vec![
                block(8, 0..64),
                block(9, 64..96),
                block(10, 96..112),
                block(11, 112..120)
            ],
        }
    );
    for port in 0..2 {
        assert_eq!(
            shape.segment_exponents(KeccakSegment::Base(port)),
            [15, 14, 13, 12]
        );
    }
    assert!(shape
        .port_family(keccak_f_lowering(), layout.clone())
        .is_ok());
    let last = (1 << 32) - 25;
    let mut call = keccak_f(1, 0, words(8));
    call.ports[0].first_address = 8 * last;
    let record = place(&call, &shape, &layout).unwrap();
    assert_eq!(record.bases, [0xffff_ffe7, 0, 0]);
    let base_cells: Vec<_> = (cells(&shape, 0, &record).into_iter())
        .filter(|(segment, _)| (8..12).contains(segment))
        .collect();
    assert_eq!(
        base_cells,
        [
            (8, 6),
            (8, 28),
            (8, 44),
            (8, 59),
            (9, 10),
            (9, 25),
            (10, 8),
            (11, 7)
        ]
    );
    call.ports[0].first_address += 8;
    assert_eq!(
        place(&call, &shape, &layout),
        Err(KeccakPortError::Base { port: 0 })
    );
}

// keep: (e) the cycle pointer keeps the trace limit of 31 bits over the 32-bit RAM domain
#[test]
fn keccak_port_shape_keeps_the_trace_limit_on_the_cycle_pointer() {
    let layout = wide_layout();
    let shape = KeccakPortShape::new(KeccakPartition::Sponge, 1, 31, &layout)
        .unwrap()
        .unwrap();
    assert_eq!(shape.cycle_pointer().widths(), [5, 5, 5, 4, 4, 4, 4]);
    assert_eq!(
        KeccakPortShape::new(KeccakPartition::Sponge, 1, 32, &layout),
        Err(KeccakPortError::Pointer(
            PointerError::TraceExponentTooLarge { log_t: 32 }
        ))
    );
}

// keep: (e) a trace exponent past u32 is rejected before narrowing, not truncated to a valid one
#[cfg(target_pointer_width = "64")]
#[test]
fn keccak_port_shape_rejects_exponents_before_narrowing() {
    let exponent = (1 << 32) + 22;
    assert_eq!(
        KeccakPortShape::new(KeccakPartition::Sponge, 1, exponent, &reference_layout()),
        Err(KeccakPortError::TraceExponent { exponent })
    );
}

// keep: (e) a call count past 2^32 records is rejected, from the first one past the cap to usize::MAX
#[cfg(target_pointer_width = "64")]
#[test]
fn keccak_port_shape_rejects_call_counts_past_the_cap() {
    assert_eq!(
        KeccakPortShape::new(
            KeccakPartition::Sponge,
            4_294_967_297,
            22,
            &reference_layout()
        ),
        Err(KeccakPortError::Calls {
            calls: 4_294_967_297
        })
    );
    assert_eq!(
        KeccakPortShape::new(KeccakPartition::Sponge, usize::MAX, 22, &reference_layout()),
        Err(KeccakPortError::Calls { calls: usize::MAX })
    );
}

// keep: (c) each allocated rank has one flag cell and the public suffix has none
#[test]
fn keccak_capacity_spans_exclude_the_virtual_suffix() {
    use crate::points::equality_table;
    use crate::stages::reduce::ports::{
        tensor_claims, EndpointField, PortEndpoint, SegmentRead, SegmentWeights,
    };
    use jolt_field::{One, Zero, F128};
    use std::collections::BTreeSet;
    use std::num::NonZeroU32;
    for capacity in [1, 13, 28, 511] {
        let layout = reference_layout();
        let shape = KeccakPortShape::with_capacity(
            KeccakPartition::Sponge,
            NonZeroU32::new(capacity).unwrap(),
            22,
            &layout,
        )
        .unwrap();
        let capacity = u64::from(capacity);
        assert_eq!(shape.records(&[], &layout).unwrap().len() as u64, capacity);
        let areas = shape.exponents();
        assert_eq!(
            areas.iter().map(|log| 1u64 << log).sum::<u64>(),
            3459 * capacity
        );
        let placement = Site::new(&layout, 22).unwrap().place(&areas).unwrap();
        let family = shape.port_family(keccak_f_lowering(), layout).unwrap();
        let geometry = shape.port_geometry(family, placement.rects()).unwrap();
        assert_eq!(geometry.capacity().unwrap(), capacity);
        let mut seen = BTreeSet::new();
        let record = vec![F128::from_raw(5); shape.record_bits()];
        let weights = equality_table(&record).unwrap();
        let value = weights.iter().take(capacity as usize).copied().sum();
        let segment = shape.first_segment(KeccakSegment::Flags).unwrap();
        let endpoint = PortEndpoint {
            record,
            fields: vec![EndpointField {
                reads: vec![SegmentRead {
                    segment,
                    weights: SegmentWeights::Columns(vec![F128::zero(), F128::one()]),
                }],
                functionals: Vec::new(),
                deferred: None,
            }],
            values: vec![value],
        };
        let claims = tensor_claims(&geometry, endpoint).unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].reads.len(), capacity.count_ones() as usize);
        for g in 0..1u64 << shape.record_bits() {
            let cell = shape.cell(g, KeccakSegment::Flags, 1);
            assert_eq!(cell.is_some(), g < capacity);
            if let Some((segment, index)) = cell {
                assert!(index < 1 << areas[segment]);
                assert!(seen.insert((segment, index)));
                let (column, row) = geometry.rects[segment].cell(index);
                assert_eq!(claims[0].lifted_at_cell(column, row), weights[g as usize]);
            }
        }
    }
}
