use super::super::family::{Selector, TileTable};
use super::{delta_bit, delta_words, result_bit, result_word, straddle_family};
use crate::points;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::reduce::ports::tests::random_fields;
use binary_jolt_arith::straddle::{Family, Pair, Segment};
use binary_jolt_arith::{AccessKind, Layout};
use jolt_field::{Zero, F128};
use std::ops::Range;

const INPUTS: usize = 72;

/// 72 inputs `(M_0, M_1, S)`: all zero, all ones, each with the other
/// extreme as source, then pseudorandom words.
fn inputs() -> Vec<([u64; 2], u64)> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let fixed = [
        ([0, 0], 0),
        ([u64::MAX; 2], u64::MAX),
        ([u64::MAX; 2], 0),
        ([0, 0], u64::MAX),
    ];
    let random = std::iter::repeat_with(|| ([next(), next()], next()));
    fixed.into_iter().chain(random).take(INPUTS).collect()
}

fn buffer(old: [u64; 2]) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&old[0].to_le_bytes());
    bytes[8..].copy_from_slice(&old[1].to_le_bytes());
    bytes
}

/// The loaded register: the little-endian slice, sign- or zero-extended,
/// or zero for a discard kind.
fn load_oracle(pair: Pair, old: [u64; 2]) -> u64 {
    let (offset, width) = (usize::from(pair.offset), usize::from(pair.kind.width()));
    let mut bytes = [0; 8];
    bytes[..width].copy_from_slice(&buffer(old)[offset..offset + width]);
    let value = u64::from_le_bytes(bytes);
    match pair.kind {
        AccessKind::LH => value as u16 as i16 as i64 as u64,
        AccessKind::LW => value as u32 as i32 as i64 as u64,
        AccessKind::LHU | AccessKind::LWU | AccessKind::LD => value,
        AccessKind::LOAD2_X0 | AccessKind::LOAD4_X0 | AccessKind::LOAD8_X0 => 0,
        other => panic!("{other:?} is not a straddling load"),
    }
}

/// The two-word buffer after the store writes the low bytes of `source`.
fn store_oracle(pair: Pair, old: [u64; 2], source: u64) -> [u64; 2] {
    let (offset, width) = (usize::from(pair.offset), usize::from(pair.kind.width()));
    let mut bytes = buffer(old);
    bytes[offset..offset + width].copy_from_slice(&source.to_le_bytes()[..width]);
    let word = |range: Range<usize>| u64::from_le_bytes(bytes[range].try_into().unwrap());
    [word(0..8), word(8..16)]
}

/// Each Boolean bit point `b`, with the bit index its equality table selects.
fn bit_points() -> Vec<(Vec<F128>, usize)> {
    (0..64_u64)
        .map(|z| {
            let point: Vec<_> = (0..6)
                .map(|i| F128::from_raw(u128::from(z >> i & 1)))
                .collect();
            let table = points::equality_table(&point).unwrap();
            let index = table.iter().position(|weight| !weight.is_zero()).unwrap();
            (point, index)
        })
        .collect()
}

fn bit(word: u64, index: usize) -> F128 {
    F128::from_raw(u128::from(word >> index & 1))
}

// keep: (c) R_h and its endpoint weights match a little-endian byte-array oracle on 72 inputs per load pair
#[test]
fn load_result_form_matches_the_byte_oracle_for_26_pairs() {
    let bit_points = bit_points();
    let mut comparisons = 0;
    for &pair in Family::StraddleLoad.pairs() {
        let reads: Vec<_> = bit_points
            .iter()
            .map(|(point, z)| {
                let mut weights = [F128::zero(); 128];
                for (out, weight) in points::equality_table(point)
                    .unwrap()
                    .into_iter()
                    .enumerate()
                {
                    if let Some(index) = result_bit(pair, out) {
                        weights[index] += weight;
                    }
                }
                (weights, *z)
            })
            .collect();
        for (old, _) in inputs() {
            let expected = load_oracle(pair, old);
            assert_eq!(result_word(pair, old), expected, "{pair:?} on {old:x?}");
            for (reads, z) in &reads {
                let folded: F128 = reads
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| !w.is_zero())
                    .map(|(i, w)| *w * bit(old[i / 64], i % 64))
                    .sum();
                assert_eq!(folded, bit(expected, *z), "{pair:?} bit {z}");
            }
            comparisons += 1;
        }
    }
    assert_eq!(comparisons, 26 * INPUTS);
}

// keep: (c) D_h and its endpoint weights match a little-endian byte-array oracle on 72 inputs per store pair, both lanes
#[test]
fn store_increment_form_matches_the_byte_oracle_for_11_pairs() {
    let bit_points = bit_points();
    let mut comparisons = 0;
    for &pair in Family::StraddleStore.pairs() {
        let reads: Vec<_> = bit_points
            .iter()
            .flat_map(|(_, z)| [0, 1].map(|lane| (delta_bit(pair, lane, *z), *z, lane)))
            .collect();
        for (old, source) in inputs() {
            let written = store_oracle(pair, old, source);
            let delta = delta_words(pair, old, source);
            assert_eq!([old[0] ^ delta[0], old[1] ^ delta[1]], written, "{pair:?}");
            for (reads, z, lane) in &reads {
                let expected = bit(old[*lane] ^ written[*lane], *z);
                let actual = reads.map_or(F128::zero(), |v| bit(old[*lane], *z) + bit(source, v));
                assert_eq!(actual, expected, "{pair:?} lane {lane} bit {z}");
            }
            comparisons += 1;
        }
    }
    assert_eq!(comparisons, 11 * INPUTS);
}

// keep: (c) for random digit widths and record counts the blocks tile each digit's nonzero columns in segment order, and a non-affine pointer is rejected
#[test]
fn straddle_family_tiles_each_digit_with_its_blocks() {
    let ram = Layout::new(1, 12, 0x7fff_8000).unwrap();
    let mut draws = random_fields(7).map(|field| field.to_raw());
    for _ in 0..32 {
        let mut widths = |bits: usize| {
            let count = 1 + (draws.next().unwrap() as usize) % bits.min(3);
            (bits, count)
        };
        let ((cycle_bits, cycle_count), (base_bits, base_count)) = (widths(9), widths(12));
        let (Ok(cycle), Ok(base)) = (
            PointerLayout::affine(cycle_bits, cycle_count),
            PointerLayout::affine(base_bits, base_count),
        ) else {
            continue;
        };
        for kind in Family::ALL {
            let records = (draws.next().unwrap() as usize) % 4;
            let family = straddle_family(
                kind,
                records,
                cycle.clone(),
                base.clone(),
                &ram,
                TileTable::scalar_fixture(kind, 1, 1 << records),
            )
            .unwrap();
            assert!(matches!(family.selector, Selector::Tiles(_)));
            assert!(family.segments.flags.is_none());
            assert_eq!(
                family.segments.words.len(),
                usize::from(kind == Family::StraddleStore)
            );
            let digits = |layout: &PointerLayout| -> Vec<u8> {
                layout
                    .chunks()
                    .iter()
                    .map(|chunk| chunk.bits.len() as u8)
                    .collect()
            };
            let order: Vec<_> = kind.segments(&digits(&cycle), &digits(&base)).collect();
            for (layout, segments) in [
                (&cycle, &family.segments.cycle),
                (&base, &family.segments.bases[0]),
            ] {
                for chunk in layout.chunks() {
                    let mut covered: Vec<_> = (segments.blocks.iter())
                        .filter(|block| chunk.columns.contains(&block.columns.start))
                        .map(|block| {
                            assert!(matches!(
                                order[block.segment],
                                Segment::Pointer { .. } | Segment::Base { .. }
                            ));
                            block.columns.clone()
                        })
                        .collect();
                    covered.sort_by_key(|columns| columns.start);
                    let tiled = covered.iter().try_fold(chunk.columns.start, |at, columns| {
                        (columns.start == at).then_some(columns.end)
                    });
                    assert_eq!(tiled, Some(chunk.columns.end));
                }
            }
        }
    }
    let balanced = PointerLayout::new(6).unwrap();
    let affine = PointerLayout::affine(8, 2).unwrap();
    assert!(straddle_family(
        Family::StraddleLoad,
        1,
        balanced,
        affine,
        &ram,
        TileTable::scalar_fixture(Family::StraddleLoad, 1, 2)
    )
    .is_err());
}

// keep: (c) the plan admits straddle families exactly in descriptor order, once each, with m_P at most LOG_T_MAX
#[test]
fn straddle_plan_admits_ordered_families_within_the_record_bound() {
    use crate::stages::memory::read::RamPortPlan;
    use crate::statement::LOG_T_MAX;
    let max = usize::from(LOG_T_MAX);
    let [load, store] = Family::ALL;
    for records in [0, 3, max, max + 1] {
        let cases: [&[(Family, usize)]; 6] = [
            &[],
            &[(load, records)],
            &[(store, records)],
            &[(load, records), (store, 1)],
            &[(store, 1), (load, records)],
            &[(load, records), (load, 1)],
        ];
        for (case, families) in cases.into_iter().enumerate() {
            let plan = RamPortPlan::default().with_straddle(families);
            let admitted = case < 4 && (case == 0 || records <= max);
            assert_eq!(plan.is_some(), admitted, "case {case} with m_P = {records}");
            let Some(plan) = plan else { continue };
            for (planned, &(family, _)) in plan.families().iter().zip(families) {
                assert_eq!(planned.id, 256 * usize::from(family.kind()));
                assert!(planned.reads_virtually());
                assert!(planned.reads_virtually());
                assert_eq!(planned.writes, family == store);
            }
        }
    }
}

// keep: (e) an omitted or zero-live class cannot supply the kind code at a live rank.
#[test]
fn straddle_link_excludes_undeclared_and_zero_live_classes() {
    use super::{kind_projection, LinkDraws, StraddlePoints};
    use crate::stages::reduce::ports::tests::random_points;
    use crate::stages::reduce::ports::PortReads;
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};

    for kind in Family::ALL {
        let pair = |i| kind.pairs()[i];
        let live = kind.pairs().len() - 1;
        let entries = RecordEntries::new([(0, 0), (live, 1)].map(|(i, n)| {
            RecordEntry::new(RecordType::straddle(pair(i)).unwrap(), 1, Some(n)).unwrap()
        }))
        .unwrap();
        let family = straddle_family(
            kind,
            1,
            PointerLayout::affine(6, 3).unwrap(),
            PointerLayout::affine(8, 4).unwrap(),
            &Layout::new(1, 8, 0).unwrap(),
            TileTable::straddle(&entries, kind).unwrap(),
        )
        .unwrap();
        let mut points = random_points(&family, 13);
        let code = |i| kind_projection(pair(i).kind);
        for rank in [0, 1] {
            points.straddle = Some(StraddlePoints {
                links: Family::ALL.map(|k| {
                    (k == kind).then(|| LinkDraws {
                        u: vec![F128::from_raw(rank)],
                        alpha: [F128::from_raw(1), F128::zero()],
                    })
                }),
                trace: [None, None],
                r_3: points.r_4.clone(),
            });
            let reads = PortReads::compile(&family, &points, &[F128::zero()], None).unwrap();
            let selected = reads.straddle().unwrap().class_sum;
            assert_eq!(selected, if rank == 0 { code(live) } else { F128::zero() });
            assert_ne!(selected, code(0));
            assert_ne!(selected, code(1));
        }
    }
}
