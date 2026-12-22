#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed projection fixtures"
)]

use super::{EqPoints, OutputMode, Projection, Request, WORD_LEN};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_verifier::bitz::bridge::claims::{SourceId, SourceShape, VirtualBitClaim};
use binary_jolt_verifier::bitz::bridge::coverage::{membership_phase, RegisteredCoverage};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
use binary_jolt_verifier::bitz::leaves::PrimitiveEndpoint;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;
use std::ops::Range;

#[test]
fn boundary_local_points_keep_coordinate_identity_and_low_first_indices() {
    let points = [
        (0..20).map(|k| F128::from_raw(123 + k)).collect::<Vec<_>>(),
        (0..20).map(|k| F128::from_raw(456 + k)).collect(),
    ];
    let mut plan = EqPoints::new();
    let a = plan.intern(&points[0]).unwrap();
    let b = plan.intern(&points[1]).unwrap();
    let copy = points[0].clone();
    let repeated = plan.intern(&copy).unwrap();
    assert_eq!(a, repeated);
    assert_ne!(a, b);
    let mut scratch = Vec::new();
    for (point, id) in points.iter().zip([a, b]) {
        let start = 1020;
        let values = plan.range(id, start..start + 12, &mut scratch);
        for (offset, &actual) in values.iter().enumerate() {
            assert_eq!(actual, eq_index(point, start + offset).unwrap());
            assert_eq!(actual, plan.weight(id, start + offset));
        }
    }
}

#[test]
fn ordered_endpoints_and_splits_match_defining_sums() {
    let point: Vec<_> = (0..7).map(|i| F128::from_raw(4 + i)).collect();
    let bit_point = [F128::from_raw(7); 6];
    let rank = OmegaTensor::word_window(128, point.clone(), &bit_point).unwrap();
    let omega = Omega::tensors(vec![rank.scaled(F128::from_raw(33))]).unwrap();
    let table = (0..WORD_LEN * 2)
        .map(|i| F128::from_raw(154 + i as u128))
        .collect::<Vec<_>>();
    let tensor = OmegaTensor::new(0, point.clone(), TableBits::Word, table.clone()).unwrap();
    let scalar_point = &point[..point.len() - 1];
    let scalar_records = 2 << scalar_point.len();
    let mut scalar = OmegaTensor::new(
        0,
        scalar_point.to_vec(),
        TableBits::Scalar,
        vec![F128::from_raw(23), F128::from_raw(19)],
    )
    .unwrap();
    scalar.coefficient = F128::from_raw(12);
    let compact = Omega::tensors(vec![tensor]).unwrap();
    let flags = Omega::tensors(vec![scalar.clone()]).unwrap();
    let requests = [
        Request {
            source: 0,
            shape: SourceShape::Word,
            omega: &omega,
        },
        Request {
            source: 0,
            shape: SourceShape::Word,
            omega: &compact,
        },
        Request {
            source: 1,
            shape: SourceShape::Scalar,
            omega: &flags,
        },
    ];

    let words: Vec<_> = (0u64..253)
        .map(|i| i.wrapping_mul(0xe5c1_16a4_96d2_b913))
        .collect();
    let scalars: Vec<_> = words.iter().map(|value| value % 7).collect();
    let load = |source, range: Range<usize>, output: &mut [u64]| {
        if source == 0 {
            assert_eq!(range, 0..words.len());
            output.copy_from_slice(&words[range]);
        } else {
            assert_eq!(range, 0..scalar_records);
            output.copy_from_slice(&scalars[range]);
        }
        Ok::<_, VerifierError>(())
    };
    let gathered = Projection::new(words.len(), &requests)
        .unwrap()
        .gather(load)
        .unwrap();
    for bit in 0..WORD_LEN {
        assert_eq!(gathered[0][0][0][bit], eq_index(&bit_point, bit).unwrap());
        let expected_rank = (128..words.len())
            .filter(|&i| words[i] >> bit & 1 != 0)
            .map(|i| eq_index(&point, i - 128).unwrap() * omega.table_tensors()[0].coefficient)
            .sum::<F128>();
        assert_eq!(gathered[0][0][1][bit], expected_rank);
        for low in 0..2 {
            assert_eq!(gathered[1][low][0][bit], table[low * WORD_LEN + bit]);
            let expected_tensor = (low..words.len())
                .step_by(2)
                .filter(|&i| words[i] >> bit & 1 != 0)
                .map(|i| eq_index(&point, i / 2).unwrap())
                .sum::<F128>();
            assert_eq!(gathered[1][low][1][bit], expected_tensor);
        }
        let expected_scalar = scalars
            .iter()
            .take(scalar_records)
            .enumerate()
            .filter(|(_, s)| **s & 1 != 0)
            .map(|(i, _)| {
                eq_index(scalar_point, i / 2).unwrap() * scalar.table()[i % 2] * scalar.coefficient
            })
            .sum::<F128>();
        assert_eq!(
            gathered[2][0][0][bit],
            if bit == 0 { F128::one() } else { F128::zero() }
        );
        assert_eq!(gathered[2][0][1][bit], expected_scalar);
    }

    let split = Projection::new(words.len(), &requests[1..])
        .unwrap()
        .split(|range, columns| {
            columns[0] = words[range.clone()].to_vec();
            columns[1] = scalars[range].to_vec();
            Ok::<_, VerifierError>(())
        })
        .unwrap();
    let word_sum = words
        .iter()
        .enumerate()
        .map(|(i, word)| {
            let value = (0..WORD_LEN)
                .filter(|bit| word >> bit & 1 != 0)
                .map(|bit| table[i % 2 * WORD_LEN + bit])
                .sum::<F128>();
            value * eq_index(&point, i / 2).unwrap()
        })
        .sum::<F128>();
    assert_eq!(split, [word_sum, gathered[2][0][1][0]]);
}

#[test]
fn compact_shape_mismatch_is_rejected_even_without_live_records() {
    let weight = Omega::tensors(vec![OmegaTensor::new(
        0,
        Vec::new(),
        TableBits::Scalar,
        vec![F128::one()],
    )
    .unwrap()])
    .unwrap();
    assert!(Projection::new(
        0,
        &[Request {
            source: 0,
            shape: SourceShape::Word,
            omega: &weight
        }]
    )
    .is_err());
}

// keep: (c) the 17 live tiles of 131,071 MULs share the 16 bit rows of one table, so each worker keeps 16 word sums
#[test]
fn tiles_reading_one_bit_table_share_its_word_sums() {
    let layout =
        Layout::new_with_configuration(19, 18, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL) * 131_071);
    let placement = RecordPlacement::new(&layout, 19, &counts, &[]).unwrap();
    let table = (0..16 * WORD_LEN as u128).map(F128::from_raw).collect();
    let point = (40..53).map(F128::from_raw).collect();
    let endpoint = PrimitiveEndpoint {
        opcode: MOpcode::MUL,
        claim: VirtualBitClaim {
            source: SourceId::Rs1Value,
            omega: Omega::tensors(vec![
                OmegaTensor::new(0, point, TableBits::Word, table).unwrap()
            ])
            .unwrap(),
            value: F128::zero(),
        },
    };
    let mut transcript = recorded_fixture(b"projection-shared-rows");
    let plan = PhaseTable::for_phases(membership_phase(&placement)).unwrap();
    let mut membership = VectorProver::for_statement(plan.planned_phases());
    let registered =
        RegisteredCoverage::register(&placement, &[endpoint], (&mut transcript, &mut membership))
            .unwrap();
    let gather = registered
        .gathers()
        .iter()
        .find(|gather| gather.source == SourceId::Rs1Value)
        .unwrap();
    let low_records: Vec<_> = gather
        .omega
        .table_tensors()
        .iter()
        .map(|tensor| tensor.low_records())
        .collect();
    assert_eq!(low_records.iter().sum::<usize>(), 13 * 16 + 8 + 4 + 2 + 1);
    let plan = Projection::new(
        placement.live() as usize,
        &[Request {
            source: 0,
            shape: SourceShape::Word,
            omega: &gather.omega,
        }],
    )
    .unwrap();
    let scratch = plan.scratch(OutputMode::Factors);
    assert_eq!(scratch.len(), 16);
    assert!(scratch.iter().all(|sums| sums.len() == WORD_LEN));
}

// keep: (c) disjoint class tiles and overlapping membership windows cost one start plus actual intersections
#[test]
fn prefix_window_visits_follow_intersections_across_stripes() {
    use super::{WindowCursor, TILE};

    let live = 24 * TILE - 17;
    let tensor = |start, len: usize| {
        let point = vec![F128::zero(); len.ilog2() as usize];
        OmegaTensor::word_window(start, point, &[F128::zero(); 6]).unwrap()
    };
    let classes = Omega::tensors(
        (0..48)
            .rev()
            .map(|i| tensor(i * (TILE / 2), TILE / 2))
            .collect(),
    )
    .unwrap();
    let membership =
        Omega::tensors(vec![tensor(0, 16 * TILE), tensor(16 * TILE, 8 * TILE)]).unwrap();
    let requests = [&classes, &membership].map(|omega| Request {
        source: 0,
        shape: SourceShape::Word,
        omega,
    });
    let plan = Projection::new(live, &requests).unwrap();
    let intersections = 48 + 24;
    for stripe in [TILE, 5 * TILE, 24 * TILE] {
        let cursors = WindowCursor::stripes(&plan.groups, live, stripe);
        let mut visits = 0;
        let mut active = Vec::new();
        for (worker, mut cursor) in cursors.into_iter().enumerate() {
            let first = worker * stripe;
            for start in (first..live.min(first + stripe)).step_by(TILE) {
                let end = live.min(start + TILE);
                cursor.tile(start, end, &mut active);
                assert_eq!(active.len(), 3);
                assert!(active.is_sorted_by_key(|a| a.window.start));
                let mut covered = [0; 2];
                for a in &active {
                    let request = plan.jobs[a.jobs[0]].request;
                    covered[request] += a.records.len();
                }
                assert_eq!(covered, [end - start; 2]);
            }
            visits += cursor.visits;
        }
        assert_eq!(visits, plan.groups.len() + intersections);
    }
    let outputs = plan
        .gather(|_, _, words| {
            words.fill(1);
            Ok(())
        })
        .unwrap();
    for (tables, count) in outputs.iter().zip([48, 2]) {
        assert_eq!(tables.len(), count);
        assert!(tables.iter().all(|table| table[1][0] == F128::one()));
    }
}

// keep: (c) Contracting a partial final tile must use the right low row and coefficient.
#[test]
fn word_map_split_matches_gathered_bits() {
    let point = (0..12).map(|i| F128::from_raw(i + 9)).collect();
    let rows = (1..=128).map(F128::from_raw).collect();
    let tensor = OmegaTensor::new(0, point, TableBits::Word, rows).unwrap();
    let omega = Omega::tensors(vec![tensor.scaled(F128::from_raw(17))]).unwrap();
    let plan = Projection::new(
        8191,
        &[Request {
            source: 0,
            shape: SourceShape::Word,
            omega: &omega,
        }],
    )
    .unwrap();
    let word = |i: usize| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let gathered = plan
        .gather(|_, range, output| {
            for (dst, value) in output.iter_mut().zip(range.map(word)) {
                *dst = value;
            }
            Ok(())
        })
        .unwrap();
    let expected = gathered[0]
        .iter()
        .map(|[a, b]| super::dot(a, b))
        .sum::<F128>();
    let split = plan
        .split(|range, columns| {
            columns[0].clear();
            columns[0].extend(range.map(word));
            Ok::<_, VerifierError>(())
        })
        .unwrap();
    assert_eq!(split, [expected]);
}
