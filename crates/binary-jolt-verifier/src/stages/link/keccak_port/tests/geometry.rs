use super::*;
use crate::stages::link::keccak_port::tests::key::ZeroBodyKey;
use crate::stages::link::pointer::MirrorCoefficients;
use crate::stages::memory::read::RamPortPlan;
use crate::stages::reduce::ports::{Functional, PortFamily, PortPoints, PortReads};
use crate::statement::tests::{fixture_header, FixtureScheme};
use crate::statement::CheckedInputs;
use binary_jolt_arith::family::segments::Site;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration, PortBytecode, PortFixture};
use common::constants::RAM_START_ADDRESS;
use jolt_field::F128;

/// A plan with each occupied partition at the record padding floor.
fn checked<'a>(key: &'a ZeroBodyKey, calls: &[KeccakCall]) -> CheckedInputs<'a, FixtureScheme> {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let source: Vec<_> = (0_u64..)
        .zip(calls)
        .map(|(i, call)| {
            fixture
                .decoder()
                .decode_instruction(call.word(), RAM_START_ADDRESS + 4 * i, false)
                .unwrap()
        })
        .collect();
    let code = PortBytecode::preprocess(&source, &layout, fixture).unwrap();
    let exponents: Vec<_> = KeccakPartition::ALL
        .into_iter()
        .filter(|&partition| {
            calls
                .iter()
                .any(|&call| KeccakPartition::of(call) == partition)
        })
        .map(|partition| (RamPortPlan::keccak_family(partition), 10))
        .collect();
    fixture_header()
        .checked(&key.preprocessing, &key.statement)
        .unwrap()
        .with_port_plan(&code, &exponents)
        .unwrap()
}

/// The shape's family over `checked`'s plan lowering and RAM, and the allocator's rectangles.
fn family(
    checked: &CheckedInputs<'_, FixtureScheme>,
    partition: KeccakPartition,
) -> (KeccakPortShape, PortFamily) {
    let layout = checked.layout().clone();
    let shape = KeccakPortShape::new(partition, 1, checked.log_T(), &layout)
        .unwrap()
        .unwrap();
    let id = RamPortPlan::keccak_family(partition);
    let lowering = checked
        .port_plan()
        .families()
        .iter()
        .find(|family| family.id == id)
        .unwrap()
        .lowering
        .clone();
    let family = shape.port_family(lowering, layout).unwrap();
    (shape, family)
}

/// Distinct nonzero field elements from `seed`.
fn draws(seed: u128, count: usize) -> Vec<F128> {
    (1..=count as u128)
        .map(|i| F128::from_raw(seed.wrapping_mul(i) ^ (i << 64) ^ 0x9e37))
        .collect()
}

// keep: (a) each partition has one padding field per port over its literal spans across all fifteen flavour sets
#[test]
fn keccak_port_geometry_builds_the_family_for_each_flavour_set() {
    let key = ZeroBodyKey::new();
    // At log T = 1 the cycle is one 1-bit chunk in segment 4; each base is one
    // 5-bit chunk of 31 cells in spans of 16, 8, 4, 2 and 1.
    let padding = [[4, 5, 6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 16, 17, 18]];
    for set in 1_usize..16 {
        let calls: Vec<_> = (0..4)
            .filter(|flavour| set >> flavour & 1 == 1)
            .map(|flavour| KECCAK[flavour])
            .collect();
        let checked = checked(&key, &calls);
        let shapes: Vec<_> = KeccakPartition::ALL
            .into_iter()
            .filter(|&partition| {
                calls
                    .iter()
                    .any(|&call| KeccakPartition::of(call) == partition)
            })
            .map(|partition| family(&checked, partition))
            .collect();
        let exponents: Vec<_> = shapes
            .iter()
            .flat_map(|(shape, _)| shape.exponents())
            .collect();
        let placement = Site::new(checked.layout(), checked.log_T())
            .unwrap()
            .place(&exponents)
            .unwrap();
        let mut rects = placement.rects();
        let mut geometries = Vec::new();
        for (shape, family) in shapes {
            let partition = shape.partition();
            let active: Vec<_> = family.lowering.active_flavours().collect();
            let expected: Vec<_> = partition
                .flavours()
                .into_iter()
                .enumerate()
                .filter_map(|(flag, call)| calls.contains(&call).then_some(flag))
                .collect();
            assert_eq!(active, expected);
            assert_eq!(shape.cycle_pointer().widths(), [1]);
            assert_eq!(shape.base_widths(), [5]);
            let (local, rest) = rects.split_at(shape.exponents().len());
            rects = rest;
            let geometry = shape.port_geometry(family, local).unwrap();
            assert_eq!(geometry.id, RamPortPlan::keccak_family(partition));
            geometries.push(geometry);
        }
        let checked = checked.with_port_families(geometries, false).unwrap();
        for geometry in checked.port_families().families() {
            check_padding(&geometry.family, &padding[..geometry.family.bases.len()]);
        }
    }
}

fn check_padding(admitted: &PortFamily, padding: &[[usize; 5]]) {
    for (port, segments) in padding.iter().enumerate() {
        assert_eq!(admitted.padding_segments(port), segments);
    }
    let points = PortPoints {
        straddle: None,
        a_ram: draws(3, admitted.ram.log_K_ram()),
        r_bit: draws(5, 6),
        r_4: draws(7, admitted.cycle.bits()),
        r_5: draws(11, admitted.cycle.bits()),
        r_3: None,
    };
    let lane = draws(13, admitted.lane_bits());
    let mirror: Vec<_> = (admitted.bases.iter())
        .map(|base| {
            MirrorCoefficients::split(base, &draws(17, MirrorCoefficients::draws(base))).unwrap()
        })
        .collect();
    let reads = PortReads::compile(admitted, &points, &lane, Some(&mirror)).unwrap();
    let fields = admitted.fields(&reads).unwrap();
    let padding_fields: Vec<_> = (fields.iter())
        .filter(|keys| {
            keys.iter()
                .any(|key| matches!(key, Functional::Padding { .. }))
        })
        .cloned()
        .collect();
    let ports = (0..padding.len()).map(|port| vec![Functional::Padding { port }]);
    assert_eq!(padding_fields, ports.collect::<Vec<_>>());
    let sent = admitted.endpoint(&reads, &points, &lane).unwrap();
    for (port, segments) in padding.iter().enumerate() {
        let field = (sent.iter())
            .find(|field| field.functionals[0].0 == Functional::Padding { port })
            .unwrap();
        let read: Vec<_> = field.reads.iter().map(|read| read.segment).collect();
        assert_eq!(read, segments);
    }
}

// keep: (e) a rectangle list off the allocator input's count, sizes or alignment is not admitted
#[test]
fn keccak_port_geometry_rejects_rects_off_the_allocator_input() {
    let key = ZeroBodyKey::new();
    let partition = KeccakPartition::Sponge;
    let checked = checked(&key, &partition.flavours());
    let (shape, family) = family(&checked, partition);
    let placement = Site::new(checked.layout(), checked.log_T())
        .unwrap()
        .place(&shape.exponents())
        .unwrap();
    let rects = placement.rects().to_vec();
    let entries = shape.exponents().len();
    assert_eq!(
        shape.port_geometry(family.clone(), &rects[1..]).err(),
        Some(KeccakPortError::RectCount {
            expected: entries,
            actual: entries - 1
        })
    );
    let rs2 = shape.first_segment(KeccakSegment::Base(1)).unwrap();
    let mut resized = rects.clone();
    resized[rs2].log_rows += 1;
    assert_eq!(
        shape.port_geometry(family.clone(), &resized).err(),
        Some(KeccakPortError::RectSize { segment: rs2 })
    );
    let mut shifted = rects;
    shifted[rs2].row += 1;
    let geometry = shape.port_geometry(family, &shifted).unwrap();
    assert!(checked.with_port_families(vec![geometry], false).is_err());
}

// keep: (e) a rectangle whose exponent sum overflows `u32` is not admitted
#[test]
fn keccak_port_geometry_rejects_an_exponent_sum_overflow() {
    let key = ZeroBodyKey::new();
    let partition = KeccakPartition::Sponge;
    let checked = checked(&key, &partition.flavours());
    let (shape, family) = family(&checked, partition);
    let placement = Site::new(checked.layout(), checked.log_T())
        .unwrap()
        .place(&shape.exponents())
        .unwrap();
    let rects = placement.rects().to_vec();
    for (log_columns, log_rows) in [(1, u32::MAX), (u32::MAX, 1)] {
        let mut overflowing = rects.clone();
        overflowing[0].log_columns = log_columns;
        overflowing[0].log_rows = log_rows;
        assert_eq!(
            shape.port_geometry(family.clone(), &overflowing).err(),
            Some(KeccakPortError::RectSize { segment: 0 })
        );
    }
}
