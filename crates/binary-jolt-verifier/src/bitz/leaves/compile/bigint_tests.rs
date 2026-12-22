#![expect(
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used,
    reason = "finite bigint fixture coordinates and valid setup"
)]

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::bigint::{BigintClass, BigintInput, BigintRecord};
use num_bigint::BigUint;
use std::sync::Arc;

use super::super::{AdviceKind, CompiledLeaves, NormalizedLeaves};
use super::{
    bigint_original, bigint_sizes, bigint_terms, CompiledClaim, IntegerLayout, Piece, PieceClass,
    PieceWeight, SourceId, F128,
};
use crate::bitz::bigint::reads::advice_claims;
use crate::bitz::bigint::{BigintClassPlacement, BigintPlacement};
use crate::bitz::piop::{Block, Rectangle};
use crate::points::equality_table;
use crate::snapshot::SnapshotIdentity;
use crate::transcript::BinaryJoltTranscript;

/// Three live records in the first block of a three-record bigint layout, a hand-split cover of
/// its rectangles, and a placement of its advice words.
struct Fixture {
    layout: IntegerLayout,
    class: &'static BigintClass,
    block: Block,
    records: [BigintRecord; 3],
    dummy: BigintRecord,
    split: [Rectangle; 3],
    placed: [(u32, Rect); 2],
    placement: BigintPlacement,
}

impl Fixture {
    fn new() -> Self {
        let mut layout = IntegerLayout::new_bigint(4).unwrap();
        let mut counts = [0; 10];
        counts[0] = 3;
        layout
            .bind_bigint_counts(&Default::default(), &counts)
            .unwrap();
        let (class, &block) = layout.bigint().unwrap();
        let high = (BigUint::from(1u32) << 256usize) - 1u32;
        let records = [
            (high.clone(), high),
            (2u32.into(), 3u32.into()),
            (5u32.into(), 7u32.into()),
        ]
        .map(|(a, b)| class.encode(BigintInput::MulMod { a: &a, b: &b }).unwrap());
        let split =
            [(0, 10, 0), (1024, 8, 4096), (1280, 0, 5120)].map(|(first_bit, log_width, offset)| {
                Rectangle {
                    block: 0,
                    first_bit,
                    log_width,
                    log_size: log_width + block.log_capacity,
                    offset,
                }
            });
        let placed = [(768, 32, 64, 5, 6), (1280, 0, 12, 2, 0)].map(
            |(first_bit, column, row, log_columns, log_rows)| {
                (
                    first_bit,
                    Rect {
                        column,
                        row,
                        log_columns,
                        log_rows,
                    },
                )
            },
        );
        let placement = BigintPlacement {
            counts,
            classes: vec![BigintClassPlacement {
                ordinal: 0,
                live: 3,
                rects: placed.to_vec(),
                pointer: None,
                ports: None,
            }],
        };
        Self {
            layout,
            class,
            block,
            records,
            dummy: class.dummy(),
            split,
            placed,
            placement,
        }
    }

    /// The dense evaluation of every set bit over all slots (dummies included), and the share of
    /// the live records' bits in each of the native pair and the nine advice words.
    fn dense_values(
        &self,
        points: &Points,
        rectangles: &[Rectangle],
        pieces: usize,
    ) -> (F128, Vec<F128>) {
        let mut value = F128::default();
        let mut splits = vec![F128::default(); pieces];
        for slot in 0..1 << self.block.log_capacity {
            let words = self
                .records
                .get(slot)
                .unwrap_or(&self.dummy)
                .logical_words();
            for bit in 0..self.class.logical_bits() {
                if (words[(bit / 64) as usize] >> (bit % 64)) & 1 == 1 {
                    let weight = points.coefficient(rectangles, slot, bit);
                    value += weight;
                    if slot < self.records.len() {
                        let word = (bit / u64::BITS) as usize;
                        let piece = match word {
                            0..=7 => 0,
                            8..=11 => 1,
                            _ => word - 10,
                        };
                        splits[piece] += weight;
                    }
                }
            }
        }
        (value, splits)
    }

    /// Each advice claim opens every live bit of its word at the dense coefficient and every dummy
    /// slot at zero; every live weight is nonzero, so one changed bit moves the claimed value.
    fn assert_advice_claims(
        &self,
        normalized: &NormalizedLeaves,
        coefficient: impl Fn(usize, u32) -> F128,
    ) {
        let block = &self.block;
        let class = self.class;
        let claims = advice_claims(&self.layout, normalized, &self.placement).unwrap();
        assert_eq!(claims.len(), 9);
        for (index, (endpoint, claim)) in normalized.advice.iter().zip(&claims).enumerate() {
            let AdviceKind::Bigint {
                first_bit: endpoint_first_bit,
                bits,
                ..
            } = endpoint.kind
            else {
                panic!("expected a bigint advice endpoint");
            };
            let word = 12 + index;
            assert_eq!(endpoint.omega.term_count(), 2);
            claim.check(7).unwrap();
            let first_bit = word as u32 * u64::BITS;
            let word_bits = (class.logical_bits() - first_bit).min(u64::BITS);
            assert_eq!(endpoint_first_bit, first_bit);
            assert_eq!(bits.width() as u32, word_bits);
            let (start, rect) = self
                .placed
                .iter()
                .rev()
                .find(|(start, _)| *start <= first_bit)
                .unwrap();
            let width = 1u64 << (rect.log_columns + rect.log_rows - block.log_capacity as u32);
            let mut opened_value = F128::default();
            let mut changed_values = Vec::new();
            for slot in 0..1 << block.log_capacity {
                for local in 0..word_bits {
                    let bit = first_bit + local;
                    let (col, row) = rect.cell(slot as u64 * width + u64::from(bit - start));
                    let opened_weight = claim.lifted_at_cell(col, row);
                    if let Some(record) = self.records.get(slot) {
                        assert_eq!(opened_weight, coefficient(slot, bit));
                        if (record.logical_words()[word] >> local) & 1 == 1 {
                            opened_value += opened_weight;
                        }
                        changed_values.push(claim.value + opened_weight);
                    } else {
                        assert_eq!(opened_weight, F128::default());
                    }
                }
            }
            assert_eq!(opened_value, claim.value);
            assert!(changed_values
                .iter()
                .all(|&changed| changed != opened_value));
        }
    }
}

/// The two distinct original tensors at one row split: rows and column equality weights each.
struct Points {
    rows: Arc<Vec<F128>>,
    columns: Vec<F128>,
    columns_weights: Vec<F128>,
    second_rows: Arc<Vec<F128>>,
    second_columns: Vec<F128>,
    second_weights: Vec<F128>,
}

impl Points {
    fn new(layout: &IntegerLayout, row_log: usize) -> Self {
        let rows: Vec<_> = (1..=1u128 << row_log).map(F128::from_raw).collect();
        let columns = vec![F128::from_raw(3); layout.log_bits() - row_log];
        let second_columns = vec![F128::from_raw(7); columns.len()];
        Self {
            columns_weights: equality_table(&columns).unwrap(),
            second_rows: Arc::new(vec![F128::from_raw(1 << 100); rows.len()]),
            second_weights: equality_table(&second_columns).unwrap(),
            rows: Arc::new(rows),
            columns,
            second_columns,
        }
    }

    /// The summed weight of both tensors at `bit` of record `slot`, read from its dense position.
    fn coefficient(&self, rectangles: &[Rectangle], slot: usize, bit: u32) -> F128 {
        let rectangle = rectangles
            .iter()
            .find(|rect| (rect.first_bit..rect.first_bit + (1 << rect.log_width)).contains(&bit))
            .unwrap();
        let position = rectangle.offset as usize
            + (slot << rectangle.log_width)
            + (bit - rectangle.first_bit) as usize;
        let (row, column) = (position % self.rows.len(), position / self.rows.len());
        self.rows[row] * self.columns_weights[column]
            + self.second_rows[row] * self.second_weights[column]
    }
}

// keep: (c) Split bigint tensors reconstruct original advice bits
#[test]
fn bigint_original_reads_cover_every_advice_bit_in_whole_and_split_rectangles() {
    let fixture = Fixture::new();
    let layout = &fixture.layout;
    let block = &fixture.block;
    let records = &fixture.records;

    for (split_layout, rectangles) in [layout.rectangles(), fixture.split.as_slice()]
        .into_iter()
        .enumerate()
    {
        for row_log in 1..=12 {
            let points = Points::new(layout, row_log);
            let mut pieces = bigint_sizes(block, 4, rectangles, &[row_log], |_, _| {})
                .unwrap()
                .into_iter()
                .map(|size| Piece::new(size.class))
                .collect::<Vec<_>>();
            assert_eq!(pieces.len(), 11);
            let mut constant = F128::default();
            for rectangle in rectangles {
                constant += bigint_original(
                    rectangle,
                    block,
                    0,
                    &points.rows,
                    &points.columns,
                    &mut pieces,
                )
                .unwrap();
            }
            let layouts = bigint_terms(block, 4, row_log).unwrap();
            let planned = [&layouts.whole, &layouts.split][split_layout];
            assert_eq!(
                planned.native,
                [
                    (
                        SourceId::RamPre,
                        (0..8).map(|offset| (offset, 1)).collect::<Vec<_>>()
                    ),
                    (
                        SourceId::RamPost,
                        (8..12).map(|offset| (offset, 1)).collect::<Vec<_>>()
                    ),
                ]
            );
            assert_eq!(
                planned.advice,
                (12..21)
                    .map(|word| (word * u64::BITS, 1))
                    .collect::<Vec<_>>()
            );
            for piece in &pieces {
                match (&piece.class, &piece.weight) {
                    (PieceClass::BigintNative { source, .. }, PieceWeight::Offsets(weights)) => {
                        let counts = weights
                            .iter()
                            .map(|(offset, weight)| (*offset, weight.term_count()))
                            .collect::<Vec<_>>();
                        assert_eq!(
                            planned
                                .native
                                .iter()
                                .find(|(group, _)| group == source)
                                .unwrap()
                                .1,
                            counts
                        );
                    }
                    (PieceClass::BigintAdvice { first_bit, .. }, PieceWeight::Original(weight)) => {
                        assert!(planned.advice.contains(&(*first_bit, weight.term_count())));
                    }
                    _ => panic!("expected a bigint source"),
                }
            }
            // Two distinct original tensors is the most the table split allows:
            // exercise separate column points before their weights are combined.
            for rectangle in rectangles {
                constant += bigint_original(
                    rectangle,
                    block,
                    0,
                    &points.second_rows,
                    &points.second_columns,
                    &mut pieces,
                )
                .unwrap();
            }

            let coefficient = |slot, bit| points.coefficient(rectangles, slot, bit);
            let (value, splits) = fixture.dense_values(&points, rectangles, pieces.len());
            let compiled = CompiledLeaves {
                claims: vec![CompiledClaim {
                    pieces,
                    constant,
                    value,
                }],
            };
            let mut transcript: BinaryJoltTranscript = SnapshotIdentity::commit_session(5).unwrap();
            let normalized = compiled
                .bind(&splits, &mut transcript)
                .unwrap()
                .normalize(|_| Ok(Default::default()))
                .unwrap();
            assert_eq!(normalized.bigint_native.len(), 2);
            let vertex = |index: usize, log: usize| {
                (0..log)
                    .map(|bit| F128::from_raw((index as u128 >> bit) & 1))
                    .collect::<Vec<_>>()
            };
            for (index, endpoint) in normalized.bigint_native.iter().enumerate() {
                let mut native_value = F128::default();
                for (offset, weight) in &endpoint.weights {
                    assert_eq!(weight.term_count(), 2);
                    for (slot, record) in records.iter().enumerate() {
                        let point = vertex(slot, block.log_capacity);
                        let word = record.logical_words()[*offset];
                        for bit in 0..u64::BITS {
                            let opened = weight.evaluate(&point, &vertex(bit as usize, 6)).unwrap();
                            assert_eq!(opened, coefficient(slot, *offset as u32 * u64::BITS + bit));
                            if word >> bit & 1 == 1 {
                                native_value += opened;
                            }
                        }
                    }
                }
                assert_eq!(native_value, endpoint.value);
                assert_eq!(native_value, splits[index]);
            }
            fixture.assert_advice_claims(&normalized, coefficient);
        }
    }
}

// keep: (c) A single pre-value combines eight bounded word lists on nine spans.
#[test]
fn nine_spans_share_one_pre_claim() {
    let layout = IntegerLayout::new_bigint(511).unwrap();
    let sizes = super::original_sizes(&layout, &[8]).unwrap();
    let mut pieces = sizes
        .iter()
        .map(|size| Piece::new(size.class))
        .collect::<Vec<_>>();
    let rows = Arc::new(vec![F128::from_raw(5); 256]);
    let columns = vec![F128::from_raw(3); layout.log_bits() - 8];
    let _ = super::original(&layout, &rows, &columns, &mut pieces).unwrap();
    assert_eq!(pieces.len(), 11);
    let PieceWeight::Offsets(pre) = &pieces[0].weight else {
        panic!("expected RAM pre")
    };
    assert_eq!(pre.len(), 8);
    for (offset, omega) in pre {
        assert_eq!(omega.term_count(), 9);
        assert_eq!(
            omega
                .table_tensors()
                .iter()
                .map(|t| t.start())
                .collect::<Vec<_>>(),
            [0, 256, 384, 448, 480, 496, 504, 508, 510],
            "offset {offset}"
        );
    }
}

// keep: (c) InvMod rank 17 is the nonzero dummy in the final two-row span.
#[test]
fn invmod_dummy_uses_the_local_live_length() {
    use crate::bitz::plan::plan_bigint_records;
    let mut counts = [0; 10];
    counts[1] = 18;
    let m = Default::default();
    let plan = plan_bigint_records(&m, &counts, 16).unwrap().unwrap();
    let mut layout = IntegerLayout::from_bigint_plan(&m, &counts, &plan.layout).unwrap();
    counts[1] = 17;
    layout.bind_bigint_counts(&m, &counts).unwrap();
    let points = Points::new(&layout, 8);
    let sizes = super::original_sizes(&layout, &[8]).unwrap();
    let mut pieces = sizes
        .iter()
        .map(|size| Piece::new(size.class))
        .collect::<Vec<_>>();
    let constant = super::original(&layout, &points.rows, &points.columns, &mut pieces).unwrap();
    let dummy = layout.bigint().unwrap().0.dummy();
    let tail = layout
        .rectangles()
        .iter()
        .find(|r| layout.rank_start(r.block) == 16)
        .unwrap();
    let mut expected = F128::default();
    for (word, value) in dummy.logical_words().iter().enumerate() {
        for bit in 0..64 {
            if value >> bit & 1 != 0 {
                let index = tail.offset as usize + (1 << tail.log_width) + 64 * word + bit;
                expected += points.rows[index % 256] * points.columns_weights[index / 256];
            }
        }
    }
    assert_ne!(expected, F128::default());
    assert_eq!(constant, expected);
}

// keep: (b) Zero fixed-column rectangles retain scheduled advice endpoints and reject nonzero values
#[test]
fn split_bigint_zero_fixed_column_keeps_advice_claims_and_rejects_nonzero() {
    use crate::bitz::exponent::claims::{planned_claim_tables, BitClaim, TensorTerm};
    use crate::bitz::leaves;
    use crate::bitz::plan::plan_bigint_records;
    use crate::stages::reduce::cycles::family::FamilyMember;
    use binary_jolt_arith::{Addon, Configuration, SHEET_COLUMNS};
    use jolt_field::One;

    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    assert!(configuration.xbigint());
    let mut counts = [0; 10];
    counts[0] = 3;
    let m = Default::default();
    let plan = plan_bigint_records(&m, &counts, 16).unwrap().unwrap();
    let layout = IntegerLayout::from_bigint_plan(&m, &counts, &plan.layout).unwrap();
    let levels = &plan.schedule.levels;
    let auxiliary = levels.aux_layout();

    let fixed_columns = [3u128, 3, 3, 0].map(F128::from_raw).to_vec();
    let planned = planned_claim_tables(levels);
    let claims: Vec<BitClaim> = planned
        .iter()
        .map(|entry| {
            let terms = entry
                .tables
                .iter()
                .map(|&table| {
                    let row_log = if table == 0 {
                        usize::from(levels.as_slice()[0].r())
                    } else {
                        usize::from(levels.as_slice()[entry.level].r())
                    };
                    let total_bits = if table == 0 {
                        layout.log_bits()
                    } else {
                        usize::from(auxiliary.tables()[table - 1].log_bits())
                    };
                    let rows = (1..=1u128 << row_log).map(F128::from_raw).collect();
                    let columns = if table == 0 {
                        assert_eq!(total_bits - row_log, fixed_columns.len());
                        fixed_columns.clone()
                    } else {
                        vec![F128::from_raw(5); total_bits - row_log]
                    };
                    TensorTerm {
                        table,
                        rows,
                        columns,
                    }
                })
                .collect();
            BitClaim {
                kind: entry.kind,
                level: entry.level,
                terms,
                value: F128::default(),
            }
        })
        .collect();

    let mut transcript: BinaryJoltTranscript = SnapshotIdentity::commit_session(16).unwrap();
    let compiled = leaves::combine(&layout, levels, &claims, &mut transcript).unwrap();
    let split_count = compiled.split_count();
    let mut splits = vec![F128::default(); split_count];
    if let Some(last) = splits.last_mut() {
        *last = compiled.claims()[0].constant();
    }
    let bound = compiled.bind(&splits, &mut transcript).unwrap();
    let (bound_leaves, _) = bound.split_decoder();
    let normalized = bound_leaves
        .normalize_endpoints(Default::default())
        .unwrap();

    // Capacity 3 splits into a 2-record span and a 1-record span for both advice regions (768, 1280).
    let placed = [
        (768, 0, 0, 8, 2),
        (768, 0, 4, 8, 1),
        (1280, 0, 6, 0, 1),
        (1280, 1, 6, 0, 0),
    ]
    .map(|(first_bit, column, row, log_columns, log_rows)| {
        (
            first_bit,
            Rect {
                column,
                row,
                log_columns,
                log_rows,
            },
        )
    });
    let placement = BigintPlacement {
        counts,
        classes: vec![BigintClassPlacement {
            ordinal: 0,
            live: 3,
            rects: placed.to_vec(),
            pointer: None,
            ports: None,
        }],
    };
    let advice = advice_claims(&layout, &normalized, &placement).unwrap();
    assert_eq!(advice.len(), 9);

    let mut zero_claims = 0usize;
    let cycle = [F128::from_raw(7), F128::from_raw(11), F128::from_raw(13)];
    let trace = vec![F128::from_raw(19); SHEET_COLUMNS];
    for (endpoint, claim) in normalized.advice.iter().zip(&advice) {
        let AdviceKind::Bigint {
            first_bit, bits, ..
        } = endpoint.kind
        else {
            panic!("expected a bigint advice endpoint");
        };
        claim.check(3).unwrap();
        let (span_rects, span_start) = if first_bit >= 1280 {
            (&placed[2..4], 1280u32)
        } else {
            (&placed[0..2], 768u32)
        };
        let mut any_nonzero = false;
        for (span_records, &(_, rect)) in [2usize, 1usize].into_iter().zip(span_rects) {
            let log_cap = span_records.trailing_zeros();
            let width = 1u64 << (rect.log_columns + rect.log_rows - log_cap);
            for slot in 0..span_records {
                for local in 0..bits.width() as u32 {
                    let (col, row) =
                        rect.cell(slot as u64 * width + u64::from(first_bit + local - span_start));
                    if claim.lifted_at_cell(col, row) != F128::default() {
                        any_nonzero = true;
                    }
                }
            }
        }
        if first_bit >= 1024 {
            assert!(!any_nonzero, "expected zero weights for bit {first_bit}");
            zero_claims += 1;
            let mut bad = claim.clone();
            bad.value = F128::one();
            let mut verify_transcript: BinaryJoltTranscript =
                SnapshotIdentity::commit_session(17).unwrap();
            let member = FamilyMember::draw(vec![bad], 3, 0, 0, &mut verify_transcript).unwrap();
            assert_eq!(
                member.trace_terminal(&cycle, &trace).unwrap(),
                F128::default()
            );
            assert_ne!(
                member.input_claim(),
                member.trace_terminal(&cycle, &trace).unwrap()
            );
        } else {
            assert!(any_nonzero, "expected nonzero weights for bit {first_bit}");
        }
    }
    assert_eq!(zero_claims, 5);
}
