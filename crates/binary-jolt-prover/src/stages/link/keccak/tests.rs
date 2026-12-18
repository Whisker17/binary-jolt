use super::native::RecordEvaluations;
use crate::stages::reduce::cycles::family::evaluate;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{BitsRow, Layout};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::link::binary::descriptor::KeccakRecordShape;
use binary_jolt_verifier::stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape};
use binary_jolt_verifier::stages::reduce::cycles::family::{TensorClaim, TensorRead, Window};
use jolt_field::{One, Zero, F128};

// keep: (c) both split targets agree with independent bit openings, including zero lanes
#[test]
fn keccak_split_targets_match_dense_bits_with_padded_lanes_and_crossing_words() {
    let shape = KeccakRecordShape::new(9, 9).unwrap();
    let layout = Layout::new(8, 10, 0).unwrap();
    let port = KeccakPortShape::new(KeccakPartition::Short, 1, 9, &layout)
        .unwrap()
        .unwrap();
    let height = 1 << 17;
    let rects = std::array::from_fn::<_, 2, _>(|view| Rect {
        column: 8,
        row: (view * height) as u64,
        log_columns: 3,
        log_rows: 17,
    });
    let mut rows: Vec<BitsRow> = vec![[0; 4]; 2 * height];
    let word = |group: usize, view: usize, lane: usize| {
        if lane >= 25 {
            return 0;
        }
        (group as u64 * 0x0010_2030_4050_6071)
            .wrapping_add((lane * 7919 + view * 37) as u64)
            .rotate_left(lane as u32)
    };
    let records: Vec<_> = (0..512)
        .map(|group| KeccakPortRecord {
            s12: std::array::from_fn(|lane| word(group, 1, lane)),
            ..port.dead().clone()
        })
        .collect();
    let inputs: Vec<[u64; 25]> = (0..512)
        .map(|group| std::array::from_fn(|lane| word(group, 0, lane)))
        .collect();
    for (view, rect) in rects.into_iter().enumerate() {
        for (group, record) in records.iter().enumerate() {
            let state: &[u64] = [&inputs[group][..], &record.s12][view];
            for (lane, &word) in state.iter().enumerate() {
                for bit in (0..64).filter(|&bit| word >> bit & 1 != 0) {
                    let (column, row) = rect.cell((group * 2048 + 64 * lane + bit) as u64);
                    rows[row as usize][column / 64] |= 1 << (column % 64);
                }
            }
        }
    }
    for lane in [24, 25, 31] {
        let mut native: Vec<_> = (0..21).map(|bit| F128::from_raw(23 + 31 * bit)).collect();
        for (bit, coordinate) in native[9..14].iter_mut().enumerate() {
            *coordinate = F128::from_raw(((lane >> bit) & 1) as u128);
        }
        let (canonical, _) = shape.permute_boundary(&native).unwrap();
        let point = native[..9].to_vec();
        let tables = RecordEvaluations::new(&records, inputs.clone(), &point).unwrap();
        let targets = tables.boundary(&shape, &native).unwrap();
        for (view, value) in targets.into_iter().enumerate() {
            let claim = TensorClaim {
                reads: vec![TensorRead {
                    rect: rects[view],
                    windows: vec![Window::Eq(canonical.clone())],
                    omitted: vec![],
                }],
                value,
            };
            assert_eq!(evaluate(&claim, &rows), value);
            if lane >= 25 {
                assert!(value.is_zero());
            }
        }
        let weights = equality_table(&point).unwrap();
        assert_eq!(weights.iter().copied().sum::<F128>(), F128::one());
        for segment in [F128::zero(), F128::one(), F128::from_raw(0x981)] {
            native[14] = segment;
            assert_eq!(tables.boundary(&shape, &native).unwrap(), targets);
        }
    }
}

// keep: (d) the two record phases bind one address each without a nonce at a zero-bit site
#[test]
fn keccak_record_stream_binds_each_partition_address_once() {
    use super::port_link::open_link_stream;
    use binary_jolt_transcript::schedule::Output;
    use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
    use binary_jolt_verifier::transcript::recorded_fixture;

    let layout = Layout::new(8, 10, 0).unwrap();
    let shapes = KeccakPartition::ALL.map(|partition| {
        KeccakPortShape::new(partition, 1, 9, &layout)
            .unwrap()
            .unwrap()
    });
    let table = PhaseTable::for_phases(shapes.iter().map(KeccakPortShape::record_phase)).unwrap();
    assert_eq!(table.nonce_bits().count(), 0);
    let mut baseline = recorded_fixture(b"keccak-record-stream");
    let mut reference = VectorProver::for_statement(table.planned_phases());
    let mut prover = recorded_fixture(b"keccak-record-stream");
    let mut phases = VectorProver::for_statement(table.planned_phases());
    let mut wire = Output::default();
    let mut expected = Vec::new();
    for (shape, address) in shapes.iter().zip([F128::from_raw(19), F128::from_raw(47)]) {
        let draw = open_link_stream(shape, address, &mut prover, &mut phases, &mut wire).unwrap();
        assert_eq!(
            draw,
            shape
                .open_link(address, &mut baseline, &mut reference)
                .unwrap()
        );
        expected.extend(address.to_raw().to_le_bytes());
        assert_eq!(wire.position(), expected.len());
        assert_eq!(prover.events(), baseline.events());
    }
    assert_eq!(phases.finish().unwrap(), reference.finish().unwrap());
    assert_eq!(wire.into_bytes(), expected);
}
