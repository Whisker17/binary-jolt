#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "geometry guards assert on invalid reads"
)]

use super::super::read::PROJECTED_ROWS;
use super::super::{CompiledRead, FamilyProver};
use binary_jolt_arith::family::segments::{Rect, MAX_LOG_ROWS};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_arith::{BitsRow, LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
use binary_jolt_verifier::key::MAX_FAMILY_EXPONENT;
use binary_jolt_verifier::stages::link::binary::descriptor::KeccakRecordShape;
use binary_jolt_verifier::stages::reduce::cycles::family::{
    FamilyMember, TensorClaim, TensorRead, Window, MAX_TABLE_VARIABLES,
};
use binary_jolt_verifier::statement::LOG_T_MAX;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::ProveRounds;
use jolt_transcript::prover_transcript;
use std::sync::atomic::Ordering;
use std::sync::Arc;

fn rectangle(c: usize, h: usize) -> Rect {
    Rect {
        column: SHEET_COLUMNS - (1 << c),
        row: (1u64 << MAX_LOG_ROWS) - (1u64 << h),
        log_columns: c as u32,
        log_rows: h as u32,
    }
}

fn assert_banked(read: &TensorRead, t: usize) {
    assert!(CompiledRead::new(read, t).is_some(), "T={t}, read={read:?}");
}

// Legacy and registered admission both place aligned dyadic rectangles with these bounds.
// Bytecode/RAM sizes only select a rectangle; translation preserves the compiler's checks.
// These dimensional partitions include every post-normalization table/selector/record split,
// including Boolean Keccak slot points, slots above T, and column-record point splits.
#[test]
fn admission_bounds_cover_every_bank_read_geometry() {
    let r = F128::from_raw(3);
    assert!(usize::from(MAX_FAMILY_EXPONENT) <= MAX_LOG_ROWS);
    assert!(KeccakRecordShape::MAX_RECORDS <= usize::from(MAX_FAMILY_EXPONENT));
    for b in 0..=MAX_LOG_ROWS + LOG_SHEET_COLUMNS {
        let mut windows = if b <= MAX_TABLE_VARIABLES {
            vec![Window::Table(vec![r; 1 << b])]
        } else {
            vec![
                Window::Eq(vec![r; b - MAX_TABLE_VARIABLES]),
                Window::Table(vec![r; 1 << MAX_TABLE_VARIABLES]),
            ]
        };
        let selector = windows.len();
        windows.extend([Window::Eq(Vec::new()), Window::Eq(Vec::new())]);
        let mut read = TensorRead {
            rect: rectangle(0, 0),
            windows,
            omitted: Vec::new(),
        };
        for c in 0..=LOG_SHEET_COLUMNS {
            for h in 0..=MAX_LOG_ROWS {
                if c + h < b {
                    continue;
                }
                read.rect = rectangle(c, h);
                read.omitted = vec![0, (1 << c) - 1];
                for n in 0..=c + h - b {
                    read.windows[selector] = Window::Eq(vec![F128::one(); c + h - b - n]);
                    read.windows[selector + 1] = Window::SharedEq(Arc::new(vec![r; n]));
                    for t in 1..=usize::from(LOG_T_MAX) {
                        assert_banked(&read, t);
                    }
                }
                if b == 0 {
                    let zero = TensorRead {
                        windows: vec![
                            Window::Table(vec![F128::zero()]),
                            Window::Eq(vec![F128::zero(); c + h]),
                        ],
                        ..read.clone()
                    };
                    for t in 1..=usize::from(LOG_T_MAX) {
                        assert_banked(&zero, t);
                    }
                }
            }
        }
        // AffineEq has no Table cap; larger windows retain their factors.
        // Binary families also use two-window Table/Eq forms within that cap.
        let n = LOG_SHEET_COLUMNS.saturating_sub(b);
        read.rect = rectangle(LOG_SHEET_COLUMNS, b + n - LOG_SHEET_COLUMNS);
        read.windows = vec![
            Window::AffineEq {
                point: vec![r; b],
                constant: F128::one(),
            },
            Window::Eq(vec![r; n]),
        ];
        assert_banked(&read, 1);
        if b <= MAX_TABLE_VARIABLES {
            read.windows[0] = Window::Table(vec![r; 1 << b]);
            assert_banked(&read, 1);
        }
    }
}

#[test]
fn malformed_bank_read_forms_are_rejected() {
    let r = F128::from_raw(2);
    let base = TensorRead {
        rect: rectangle(2, 2),
        windows: vec![
            Window::Table(vec![F128::one(); 4]),
            Window::Eq(Vec::new()),
            Window::Eq(vec![r; 2]),
        ],
        omitted: Vec::new(),
    };
    assert_banked(&base, 3);
    for windows in [
        Vec::new(),
        vec![Window::Table(vec![F128::one(); 4]), Window::Eq(Vec::new())],
        vec![Window::Table(vec![r; 3]), Window::Eq(vec![r; 2])],
        vec![
            Window::AffineEq {
                point: vec![r; usize::BITS as usize],
                constant: F128::zero(),
            },
            Window::Eq(Vec::new()),
        ],
    ] {
        let read = TensorRead {
            windows,
            ..base.clone()
        };
        assert!(CompiledRead::new(&read, 3).is_none(), "{read:?}");
    }
    for (column, row, log_columns, log_rows, point_bits) in [
        (0, 0, 3, 2, 0),
        (0, 0, 9, 2, 9),
        (0, 0, usize::BITS, 2, 2),
        (usize::MAX - 3, 0, 2, 2, 2),
        (1, 0, 2, 2, 2),
        (256, 0, 2, 2, 2),
        (0, 1, 2, 2, 2),
        (0, 0, 2, 4, 2),
        (0, 0, 2, 1, 2),
    ] {
        let mut read = base.clone();
        read.rect = Rect {
            column,
            row,
            log_columns,
            log_rows,
        };
        read.windows[2] = Window::Eq(vec![r; point_bits]);
        assert!(CompiledRead::new(&read, 3).is_none(), "{read:?}");
    }
    // These are genuine equality factors, including Keccak's non-Boolean slot point.
    for first in [
        Window::Eq(vec![r; 2]),
        Window::SharedEq(Arc::new(vec![r; 2])),
    ] {
        let read = TensorRead {
            windows: vec![first, Window::Eq(Vec::new()), Window::Eq(vec![r; 2])],
            ..base.clone()
        };
        assert_banked(&read, 3);
    }
    for windows in [
        vec![Window::Eq(vec![r; 4]), Window::Table(vec![F128::one()])],
        vec![Window::AffineEq {
            point: vec![r; 4],
            constant: F128::zero(),
        }],
    ] {
        assert_banked(
            &TensorRead {
                windows,
                ..base.clone()
            },
            3,
        );
    }
    assert_banked(
        &TensorRead {
            rect: rectangle(0, 0),
            windows: Vec::new(),
            omitted: Vec::new(),
        },
        3,
    );
    let mut read = base;
    read.windows[1] = Window::Eq(vec![r]);
    read.rect = rectangle(2, 3);
    assert_banked(&read, 3);
    read.windows[1] = Window::Table(vec![F128::one()]);
    read.rect = rectangle(2, 2);
    assert_banked(&read, 3);
    read.windows = vec![Window::Table(vec![F128::one(); 16])];
    read.rect.row = 0;
    let claim = TensorClaim {
        reads: vec![read],
        value: F128::zero(),
    };
    let mut transcript = prover_transcript::<LaneKeccak>(&[91; 32], &[7u64; 4]);
    let member = FamilyMember::draw(vec![claim], 3, 0, 0, &mut transcript).unwrap();
    assert!(FamilyProver::new(&member, &[[0; 4]; 8]).is_ok());
}

// keep: (b) padding 458,752 live ranks would move pointer spans into a native word, adding a full trace-word projection
#[test]
fn rank_padding_adds_no_projected_trace_word() {
    let base =
        Layout::new_with_configuration(6, 6, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL) * 458_752);
    let (layout, placement) = RecordPlacement::with_native_layout(&base, 19, &counts, &[]).unwrap();
    let pointer = placement.pointer().unwrap();
    assert_eq!(
        (layout.used_columns(), pointer.widths()),
        (109, &[4, 4, 4, 4, 3][..])
    );
    let point = |seed: u128, width: usize| -> Vec<F128> {
        (0..width)
            .map(|i| F128::from_raw((seed + i as u128 + 1) * 0x1234_5678_9abc_def1))
            .collect()
    };
    let certificate = PointerCertificate::new(
        &placement,
        &point(20, 19),
        point(30, 19),
        &point(31, PointerCertificate::planned_read_count(&placement) - 1),
    )
    .unwrap();
    let values = vec![F128::zero(); certificate.read_count()];
    let claims = certificate.claims(&point(40, 19), &values).unwrap();
    let geometry = placement.geometry();
    let mut transcript = prover_transcript::<LaneKeccak>(&[93; 32], &[7u64; 4]);
    let member = FamilyMember::draw(
        claims,
        19,
        geometry.log_committed_sheets(),
        layout.log_sheets(),
        &mut transcript,
    )
    .unwrap();
    let rows: Vec<BitsRow> = (0..1u64 << geometry.log_rows())
        .map(|row| std::array::from_fn(|word| row.rotate_left(7 * word as u32) ^ 0x936d_a521))
        .collect();
    let mut prover = FamilyProver::new(&member, &rows).unwrap();
    let before = PROJECTED_ROWS.load(Ordering::Relaxed);
    let mut previous = member.input_claim();
    for round in 0..19 {
        let challenge = (round > 0).then(|| F128::from_raw(23 * round as u128 + 5));
        previous = prover
            .prove_round(challenge, round, previous)
            .unwrap()
            .evaluate(F128::from_raw(23 * (round as u128 + 1) + 5));
    }
    // Two full trace words plus early siblings; padding projects a third word.
    let projected = PROJECTED_ROWS.load(Ordering::Relaxed) - before;
    assert!(projected <= 1_076_224, "{projected} source rows");
    assert_eq!(placement.advice().unwrap().ranks(), 458_752);
}

// keep: (c) parallel odd-start ZeroInterval::bind, fused bind_and_sum_pairs, and byte-bucket tile projection match dense references
#[test]
fn odd_start_wave_bind_fused_sum_and_byte_bucket_projection_match_dense() {
    use super::super::sources::{
        project_tile_words, project_tile_words_with_scratch, TileBucketScratch, ZeroInterval,
    };
    use binary_jolt_kernels::round::bind_pair;
    use binary_jolt_verifier::points::{eq_index, equality_table};
    use jolt_field::{Zero, F128};

    let field = |k: usize| F128::from_raw(((k as u128) * 0x9e37_79b9_7f4a_7c15) ^ 0x55aa_33cc);
    let challenge = F128::from_raw(0x1234_5678_9abc_def0);
    let all = (0usize, 1 << 13);
    for (start, len, support) in [
        (3usize, 5000usize, all),
        (5, 5001, all),
        (4, 5001, all),
        (1, 2, all),
        (0, 16384, (1123, 3871)),
        (9, 16386, (1217, 4099)),
    ] {
        let values: Vec<F128> = (0..len).map(|i| field(i + start)).collect();
        let new_start = start / 2;
        let new_len = (start + len).div_ceil(2) - new_start;
        let expected_bound: Vec<F128> = (0..new_len)
            .map(|k| {
                let idx = 2 * (new_start + k);
                let lo = idx
                    .checked_sub(start)
                    .and_then(|o| values.get(o))
                    .copied()
                    .unwrap_or_default();
                let hi = (idx + 1)
                    .checked_sub(start)
                    .and_then(|o| values.get(o))
                    .copied()
                    .unwrap_or_default();
                bind_pair(lo, hi, challenge)
            })
            .collect();
        let mut standalone = ZeroInterval {
            start,
            values: values.clone(),
        };
        standalone.bind(challenge);
        assert_eq!(standalone.start, new_start);
        assert_eq!(standalone.values, expected_bound);

        let point: Vec<F128> = (0..13).map(|i| field(1000 + i)).collect();
        let low = equality_table(&point[..8]).unwrap();
        let high = &point[8..];
        let mut fused = ZeroInterval { start, values };
        let sums = fused
            .bind_and_sum_pairs(challenge, support, &low, high)
            .unwrap();
        assert_eq!(fused.start, new_start);
        assert_eq!(fused.values, expected_bound);
        let mut expected_sums = [F128::zero(); 2];
        for p in (new_start / 2).max(support.0)..(new_start + new_len).div_ceil(2).min(support.1) {
            let w = low[p % low.len()] * eq_index(high, p / low.len()).unwrap();
            let a = fused.at(2 * p);
            let b = fused.at(2 * p + 1);
            expected_sums[0] += w * a;
            expected_sums[1] += w * (a + b);
        }
        assert_eq!(sums, expected_sums);
    }

    let tile: Vec<F128> = (0..512).map(|i| field(2000 + i)).collect();
    let words: Vec<u64> = (0..512)
        .map(|i| {
            if i % 7 == 0 {
                0
            } else {
                (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            }
        })
        .collect();
    let mut scratch = TileBucketScratch::default();
    for mask in [u64::MAX, 0x00ff_00ff_ff00_00ff, 0x0000_0000_0000_0055] {
        let actual = project_tile_words(&tile, mask, 0, &|i| words[i]);
        let reused = project_tile_words_with_scratch(&mut scratch, &tile, mask, 0, &|i| words[i]);
        let mut expected = [F128::zero(); 64];
        for (i, &w) in tile.iter().enumerate() {
            let masked = words[i] & mask;
            for (bit, slot) in expected.iter_mut().enumerate() {
                if (masked >> bit) & 1 == 1 {
                    *slot += w;
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(reused, expected);
    }
}

// keep: (b) overflowing point.len() + log_committed_sheets rejects empty rows instead of wrapping
#[test]
fn column_values_rejects_overflowing_exponent_sum() {
    use crate::error::BinaryJoltProverError;

    let err =
        super::super::column_values(&[], usize::BITS as usize - 1, &[F128::zero()]).unwrap_err();
    assert!(matches!(
        err,
        BinaryJoltProverError::RowCount {
            expected: usize::MAX,
            ..
        }
    ));
}

// keep: (c) byte-bucketed slot_coefficients matches direct bit-level evaluation across slot widths and bound prefixes
#[test]
fn bucketed_slot_coefficients_match_direct_definition() {
    use super::super::banks::SlotMaps;
    use super::super::sources::{SourcePattern, WordSource};
    use binary_jolt_verifier::points::equality_table;
    use jolt_field::{Zero, F128};
    use std::sync::Arc;

    let field = |k: usize| F128::from_raw(((k as u128) * 0x9e37_79b9_7f4a_7c15) ^ 0x1357_2468);
    let log_t = 10usize;
    let rows: Vec<BitsRow> = (0..1usize << log_t)
        .map(|r| {
            let w = if r % 11 == 0 {
                0
            } else {
                (r as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            };
            [w, !w, w.rotate_left(13), w >> 3]
        })
        .collect();
    for (slot_bits, bound_len, records) in [
        (1usize, 0usize, 256usize),
        (2, 1, 256),
        (6, 4, 15),
        (6, 3, 0),
    ] {
        let period = 1usize << slot_bits;
        let pattern: Vec<u64> = (0..period)
            .map(|s| 0x55aa_00ff_u64.rotate_left(s as u32 * 5))
            .collect();
        let source = WordSource {
            sheet_start: 0,
            word: 2,
            log_t,
            regions: [Arc::new(SourcePattern {
                start: 0,
                log_rows: log_t,
                period_bits: slot_bits,
                pattern: pattern.clone(),
                retained_rows: records * period,
                discovery_words: 0,
            })],
        };
        let bound: Vec<F128> = (0..bound_len).map(|i| field(10 + i)).collect();
        let phi_len = 1usize << (slot_bits - bound_len);
        let phi: Vec<[F128; 64]> = (0..phi_len)
            .map(|p| std::array::from_fn(|b| field(100 + 64 * p + b)))
            .collect();
        let equality: Vec<F128> = (0..records).map(|r| field(500 + r)).collect();
        let got = source
            .slot_coefficients(&phi, &equality, &rows, &bound)
            .unwrap();

        let round_bit = 1usize << bound_len;
        let prefix_mask = round_bit - 1;
        let weights = equality_table(&bound).unwrap();
        let mut expected = [F128::zero(); 3];
        for index in 0..(phi_len / 2) * round_bit {
            let pair = &phi.as_chunks::<2>().0[index / round_bit];
            let slot = ((index & !prefix_mask) << 1) | (index & prefix_mask);
            let map = SlotMaps::new(weights[index & prefix_mask], &pair[0], &pair[1]);
            map.accumulate(&mut expected, pattern[slot], pattern[slot + round_bit]);
            for (record, &eq) in equality.iter().enumerate() {
                let base = record * period;
                let lo = rows[base + slot][2] ^ pattern[slot];
                let hi = rows[base + slot + round_bit][2] ^ pattern[slot + round_bit];
                let mut sums = [F128::zero(); 3];
                map.accumulate(&mut sums, lo, hi);
                for (dst, s) in expected.iter_mut().zip(sums) {
                    *dst += eq * s;
                }
            }
        }
        assert_eq!(got, expected);
    }
}
