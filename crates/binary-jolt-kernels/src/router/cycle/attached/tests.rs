#![expect(
    clippy::unwrap_used,
    reason = "small fixed fixtures have valid domains and completion order"
)]

use super::{
    AttachmentEndpoint, AttachmentGroup, AttachmentSums, AttachmentTerm, CycleAttachments,
    CycleSourceColumn, DenseRoundPlan, Source, UnivariatePoly,
};
use crate::router::cycle::SourceLayout;
use crate::router::cycle::SparseCycleColumn;
use jolt_field::{Accumulator, Zero, F128};
use rayon::prelude::*;

/// Runs one attached round and returns each tile's group sums.
fn tile_sums<const BIND: bool>(
    terms: &mut CycleAttachments,
    plan: DenseRoundPlan,
    challenge: F128,
) -> Vec<AttachmentSums> {
    let mut round = terms.round(plan);
    let groups = round.groups();
    let tiles = round.tiles();
    tiles
        .enumerate()
        .map(|(chunk, tile)| {
            let mut sums = AttachmentSums::new(groups);
            tile.accumulate(chunk, BIND, challenge, &[], &mut sums);
            sums
        })
        .collect()
}

/// Runs one attached round over every tile and returns each group's sums.
fn run_round<const BIND: bool>(
    terms: &mut CycleAttachments,
    plan: DenseRoundPlan,
    challenge: F128,
) -> AttachmentSums {
    let sums = tile_sums::<BIND>(terms, plan, challenge);
    let groups = sums.first().map_or(0, |sums| sums.0.len());
    sums.into_iter()
        .fold(AttachmentSums::new(groups), AttachmentSums::merge)
}

fn sparse_attachment(source: &[F128; 16], weights: &[F128; 16]) -> CycleAttachments {
    let column = |rows: &[F128; 16]| {
        let entries = rows.iter().copied().enumerate().collect();
        SparseCycleColumn::new(4, entries).unwrap()
    };
    CycleAttachments::new(
        vec![CycleSourceColumn::Sparse(column(source))],
        vec![column(weights)],
        4,
    )
    .unwrap()
}

fn line_at(&[lo, hi]: &[F128; 2], point: F128) -> F128 {
    (F128::from_raw(1) + point) * lo + point * hi
}

fn dense_message_at(source: &[F128], weights: &[F128], point: F128) -> F128 {
    let (source_pairs, _) = source.as_chunks::<2>();
    let (weight_pairs, _) = weights.as_chunks::<2>();
    source_pairs
        .iter()
        .zip(weight_pairs)
        .map(|(s, w)| line_at(s, point) * line_at(w, point))
        .sum()
}

fn assert_dense_message(message: &UnivariatePoly<F128>, source: &[F128], weights: &[F128]) {
    for point in [F128::zero(), F128::from_raw(1), F128::from_raw(11)] {
        assert_eq!(
            message.evaluate(point),
            dense_message_at(source, weights, point),
            "message at {point:?}"
        );
    }
}

#[test]
fn attachment_tiles_preserve_boundary_pairs_and_empty_tiles() {
    let source = [3, 0, 0, 5, 9, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12].map(F128::from_raw);
    let weights = [0, 0, 11, 0, 17, 7, 0, 0, 0, 0, 0, 0, 19, 0, 13, 23].map(F128::from_raw);
    let zero = F128::zero();
    let one = F128::from_raw(1);
    let point = F128::from_raw(11);
    let mut terms = sparse_attachment(&source, &weights);
    let tiles = tile_sums::<false>(
        &mut terms,
        DenseRoundPlan::new::<false>(16, 8, 2, SourceLayout::Dense).unwrap(),
        zero,
    );
    assert_eq!(tiles.len(), 4);
    for (tile, partial) in tiles.iter().enumerate() {
        let [constant, leading] = partial.0[0].map(Accumulator::reduce);
        let rows = 4 * tile..4 * (tile + 1);
        let evaluate =
            |point| dense_message_at(&source[rows.clone()], &weights[rows.clone()], point);
        let at_zero = evaluate(zero);
        let at_one = evaluate(one);
        let linear_interpolant = (one + point) * at_zero + point * at_one;
        assert_eq!(constant, at_zero, "tile {tile} constant");
        assert_eq!(
            leading * point * (one + point),
            evaluate(point) + linear_interpolant,
            "tile {tile} quadratic term"
        );
    }
    let sums = tiles
        .into_iter()
        .fold(AttachmentSums::new(1), AttachmentSums::merge);
    terms.publish_round(0, sums).unwrap();
    let claim =
        dense_message_at(&source, &weights, zero) + dense_message_at(&source, &weights, one);
    assert_dense_message(&terms.channel().round(0, claim).unwrap(), &source, &weights);
}

#[test]
fn dense_source_visits_weighted_pairs_by_tile() {
    let zero = F128::zero();
    let one = F128::from_raw(1);
    let source = std::array::from_fn(|index| F128::from_raw(index as u128 + 1));
    let mut weights = [zero; 16];
    weights[4] = F128::from_raw(7);
    weights[15] = F128::from_raw(19);
    let mut terms = sparse_attachment(&source, &weights);
    terms.sources[0] = Source::Dense(source.to_vec());
    let sums = run_round::<false>(
        &mut terms,
        DenseRoundPlan::new::<false>(16, 8, 2, SourceLayout::Dense).unwrap(),
        zero,
    );
    terms.publish_round(0, sums).unwrap();
    let claim =
        dense_message_at(&source, &weights, zero) + dense_message_at(&source, &weights, one);
    assert_dense_message(&terms.channel().round(0, claim).unwrap(), &source, &weights);
}

fn assert_crossover_messages(source: &[F128; 16], weights: &[F128; 16]) {
    let zero = F128::zero();
    let one = F128::from_raw(1);
    let bind = F128::from_raw(7);
    let mut terms = sparse_attachment(source, weights);
    let channel = terms.channel();
    let sums = run_round::<false>(
        &mut terms,
        DenseRoundPlan::new::<false>(16, 8, 2, SourceLayout::Dense).unwrap(),
        zero,
    );
    terms.publish_round(0, sums).unwrap();
    let claim = dense_message_at(source, weights, zero) + dense_message_at(source, weights, one);
    let before = channel.round(0, claim).unwrap();
    assert_dense_message(&before, source, weights);

    terms.prepare(Some(bind)).unwrap();
    let sums = run_round::<true>(
        &mut terms,
        DenseRoundPlan::new::<true>(16, 4, 2, SourceLayout::Dense).unwrap(),
        bind,
    );
    terms.publish_round(1, sums).unwrap();
    let after = channel.round(1, before.evaluate(bind)).unwrap();

    let restrict = |rows: &[F128; 16]| {
        let (pairs, _) = rows.as_chunks::<2>();
        pairs
            .iter()
            .map(|pair| line_at(pair, bind))
            .collect::<Vec<_>>()
    };
    assert_dense_message(&after, &restrict(source), &restrict(weights));
}

fn crossover_columns() -> ([F128; 16], [F128; 16]) {
    // The first bind leaves three sparse rows and fills all eight even-support rows.
    let sparse = [0, 0, 0, 21, 0, 0, 0, 0, 0, 0, 13, 0, 0, 0, 0, 29].map(F128::from_raw);
    let even_rows = [1, 0, 3, 0, 5, 0, 7, 0, 9, 0, 11, 0, 13, 0, 15, 0].map(F128::from_raw);
    (sparse, even_rows)
}

#[test]
fn attachment_sparse_source_matches_dense_weight_after_crossover() {
    let (sparse, even_rows) = crossover_columns();
    assert_crossover_messages(&sparse, &even_rows);
}

#[test]
fn attachment_dense_source_matches_sparse_weight_after_crossover() {
    let (sparse, even_rows) = crossover_columns();
    assert_crossover_messages(&even_rows, &sparse);
}

#[test]
fn attached_sparse_source_keeps_neighbour_outside_weight_support() {
    let w = F128::from_raw(5);
    let b = F128::from_raw(23);
    let r = F128::from_raw(7);
    let mut terms = CycleAttachments::new(
        vec![CycleSourceColumn::Sparse(
            SparseCycleColumn::new(1, vec![(1, b)]).unwrap(),
        )],
        vec![SparseCycleColumn::new(1, vec![(0, w)]).unwrap()],
        1,
    )
    .unwrap();
    let channel = terms.channel();
    let sums = run_round::<false>(
        &mut terms,
        DenseRoundPlan::new::<false>(2, 1, 1, SourceLayout::Dense).unwrap(),
        F128::zero(),
    );
    terms.publish_round(0, sums).unwrap();
    assert_eq!(
        channel.round(0, F128::zero()).unwrap().evaluate(r),
        w * b * r * (F128::from_raw(1) + r)
    );
    terms.finish(r).unwrap();
    assert_eq!(channel.endpoints().unwrap(), &[b * r]);
}

#[test]
fn attached_quadratic_preserves_an_inconsistent_incoming_claim() {
    let a = F128::from_raw(11);
    let b = F128::from_raw(23);
    let w = F128::from_raw(5);
    let claim = F128::from_raw(99);
    let mut terms = CycleAttachments::new(
        vec![CycleSourceColumn::Dense(vec![a, b])],
        vec![SparseCycleColumn::new(1, vec![(0, w)]).unwrap()],
        1,
    )
    .unwrap();
    let channel = terms.channel();
    let sums = run_round::<false>(
        &mut terms,
        DenseRoundPlan::new::<false>(2, 1, 1, SourceLayout::Dense).unwrap(),
        F128::zero(),
    );
    terms.publish_round(0, sums).unwrap();
    let message = channel.round(0, claim).unwrap();
    assert_ne!(claim, a * w);
    assert_eq!(message.coefficients()[0], a * w);
    assert_eq!(message.coefficients()[2], (a + b) * w);
    assert_eq!(
        message.evaluate(F128::zero()) + message.evaluate(F128::from_raw(1)),
        claim
    );
}

#[test]
fn attached_cycle_round_preserves_off_record_neighbour() {
    let w = F128::from_raw(5);
    let a = F128::from_raw(11);
    let b = F128::from_raw(23);
    let r = F128::from_raw(7);
    let mut terms = CycleAttachments::new(
        vec![CycleSourceColumn::Dense(vec![a, b])],
        vec![SparseCycleColumn::new(1, vec![(0, w)]).unwrap()],
        1,
    )
    .unwrap();
    let channel = terms.channel();
    let sums = run_round::<false>(
        &mut terms,
        DenseRoundPlan::new::<false>(2, 1, 1, SourceLayout::Dense).unwrap(),
        F128::zero(),
    );
    terms.publish_round(0, sums).unwrap();
    let at_r = channel.round(0, w * a).unwrap().evaluate(r);
    assert_eq!(at_r, w * (F128::from_raw(1) + r) * (a + r * (a + b)));
    assert_ne!(
        at_r,
        w * (F128::from_raw(1) + r) * a * (F128::from_raw(1) + r)
    );
    terms.finish(r).unwrap();
    assert_eq!(channel.endpoints().unwrap(), &[a + r * (a + b)]);
}

// keep: (c) grouped sums and endpoints match each group's defining sum over shared banks
#[test]
fn groups_share_a_dense_source_and_report_weight_endpoints() {
    let one = F128::from_raw(1);
    let raw = |values: [u128; 4]| values.map(F128::from_raw);
    let (s, t) = (raw([3, 5, 7, 11]), raw([2, 0, 13, 17]));
    let (w0, w1) = (raw([19, 0, 0, 23]), raw([0, 29, 31, 0]));
    let (c, k) = (F128::from_raw(37), F128::from_raw(43));
    let sparse = |rows: [F128; 4]| {
        SparseCycleColumn::new(2, rows.iter().copied().enumerate().collect()).unwrap()
    };
    let term = |source, weight, coefficient| AttachmentTerm {
        source,
        weight,
        coefficient,
    };
    let mut terms = CycleAttachments::grouped(
        vec![None, None],
        vec![sparse(w0), sparse(w1)],
        vec![
            AttachmentGroup {
                terms: vec![term(Some(0), 0, c), term(Some(1), 0, one)],
                endpoints: vec![AttachmentEndpoint::Source(1), AttachmentEndpoint::Weight(0)],
            },
            AttachmentGroup {
                terms: vec![term(Some(0), 1, one), term(None, 1, k)],
                endpoints: vec![AttachmentEndpoint::Source(0), AttachmentEndpoint::Weight(1)],
            },
        ],
        2,
    )
    .unwrap();
    terms
        .materialize(vec![s.to_vec(), t.to_vec()], SourceLayout::Dense)
        .unwrap();
    let channels = terms.channels();
    let groups = |s: &[F128], t: &[F128], w0: &[F128], w1: &[F128], x: F128| {
        [
            c * dense_message_at(s, w0, x) + dense_message_at(t, w0, x),
            dense_message_at(s, w1, x) + k * dense_message_at(&[one; 4][..w1.len()], w1, x),
        ]
    };
    let restrict = |rows: &[F128], r: F128| {
        rows.as_chunks::<2>()
            .0
            .iter()
            .map(|pair| line_at(pair, r))
            .collect::<Vec<_>>()
    };
    let r = [F128::from_raw(7), F128::from_raw(41)];
    let mut tables = [s.to_vec(), t.to_vec(), w0.to_vec(), w1.to_vec()];
    for round in 0..2 {
        let bind = (round == 1).then_some(r[0]);
        terms.prepare(bind).unwrap();
        let plan = if round == 0 {
            DenseRoundPlan::new::<false>(4, 2, 1, SourceLayout::Dense).unwrap()
        } else {
            DenseRoundPlan::new::<true>(4, 1, 1, SourceLayout::Dense).unwrap()
        };
        let sums = if round == 0 {
            run_round::<false>(&mut terms, plan, F128::zero())
        } else {
            run_round::<true>(&mut terms, plan, r[0])
        };
        terms.publish_round(round, sums).unwrap();
        if round == 1 {
            terms.compact_with_plan(plan, false).unwrap();
            tables = tables.map(|table| restrict(&table, r[0]));
        }
        let [s, t, w0, w1] = &tables;
        let value = |x| groups(s, t, w0, w1, x);
        for (group, channel) in channels.iter().enumerate() {
            let claim = value(F128::zero())[group] + value(one)[group];
            let message = channel.round(round, claim).unwrap();
            for x in [F128::zero(), one, F128::from_raw(11)] {
                assert_eq!(
                    message.evaluate(x),
                    value(x)[group],
                    "group {group} round {round}"
                );
            }
        }
    }
    terms.finish(r[1]).unwrap();
    let at = |rows: [F128; 4]| {
        line_at(
            &[
                line_at(&[rows[0], rows[1]], r[0]),
                line_at(&[rows[2], rows[3]], r[0]),
            ],
            r[1],
        )
    };
    assert_eq!(channels[0].endpoints().unwrap(), &[at(t), at(w0)]);
    assert_eq!(channels[1].endpoints().unwrap(), &[at(s), at(w1)]);
}

// keep: (c) terms of two groups read one stored sparse source through their own cursors
#[test]
fn groups_share_one_sparse_source() {
    let one = F128::from_raw(1);
    let raw = |values: [u128; 4]| values.map(F128::from_raw);
    let (s, w0, w1) = (raw([3, 0, 7, 11]), raw([19, 5, 0, 23]), raw([0, 29, 31, 0]));
    let c = F128::from_raw(37);
    let sparse = |rows: [F128; 4]| {
        SparseCycleColumn::new(2, rows.iter().copied().enumerate().collect()).unwrap()
    };
    let term = |weight, coefficient| AttachmentTerm {
        source: Some(0),
        weight,
        coefficient,
    };
    let group = |weight, coefficient| AttachmentGroup {
        terms: vec![term(weight, coefficient)],
        endpoints: vec![AttachmentEndpoint::Source(0)],
    };
    let mut terms = CycleAttachments::grouped(
        vec![Some(sparse(s))],
        vec![sparse(w0), sparse(w1)],
        vec![group(0, c), group(1, one)],
        2,
    )
    .unwrap();
    let channels = terms.channels();
    let sums = run_round::<false>(
        &mut terms,
        DenseRoundPlan::new::<false>(4, 2, 1, SourceLayout::Dense).unwrap(),
        F128::zero(),
    );
    terms.publish_round(0, sums).unwrap();
    for (channel, (weights, scale)) in channels.iter().zip([(&w0, c), (&w1, one)]) {
        let claim = scale
            * (dense_message_at(&s, weights, F128::zero()) + dense_message_at(&s, weights, one));
        let message = channel.round(0, claim).unwrap();
        for x in [F128::zero(), one, F128::from_raw(11)] {
            assert_eq!(
                message.evaluate(x),
                scale * dense_message_at(&s, weights, x)
            );
        }
    }
    let r = [F128::from_raw(7), F128::from_raw(41)];
    terms.prepare(Some(r[0])).unwrap();
    let sums = run_round::<true>(
        &mut terms,
        DenseRoundPlan::new::<true>(4, 1, 1, SourceLayout::Dense).unwrap(),
        r[0],
    );
    terms.publish_round(1, sums).unwrap();
    let restrict = |rows: &[F128; 4]| {
        [
            line_at(&[rows[0], rows[1]], r[0]),
            line_at(&[rows[2], rows[3]], r[0]),
        ]
    };
    let bound = restrict(&s);
    for (channel, (weights, scale)) in channels.iter().zip([(&w0, c), (&w1, one)]) {
        let weights = restrict(weights);
        let value = |x| scale * dense_message_at(&bound, &weights, x);
        let message = channel.round(1, value(F128::zero()) + value(one)).unwrap();
        for x in [F128::zero(), one, F128::from_raw(11)] {
            assert_eq!(message.evaluate(x), value(x));
        }
    }
    terms.finish(r[1]).unwrap();
    let at = |rows: [F128; 4]| {
        line_at(
            &[
                line_at(&[rows[0], rows[1]], r[0]),
                line_at(&[rows[2], rows[3]], r[0]),
            ],
            r[1],
        )
    };
    for channel in &channels {
        assert_eq!(channel.endpoints().unwrap(), &[at(s)]);
    }
}

fn reduce_sums(AttachmentSums(sums): &AttachmentSums) -> Vec<[F128; 2]> {
    sums.iter()
        .map(|pair| pair.map(Accumulator::reduce))
        .collect()
}

// keep: (b) regression for P1 quadratic cursor scans on K=512 disjoint sparse deferred terms
#[test]
fn deferred_tile_streamer_disjoint_sparse_terms_avoid_quadratic_scans() {
    let log_t = 14;
    let k = 512;
    let groups_count = 4;
    let bind = F128::from_raw(7);
    let weights = (0..k)
        .map(|i| SparseCycleColumn::new(log_t, vec![(32 * i, F128::from_raw(1))]).unwrap())
        .collect();
    let mut groups = (0..groups_count)
        .map(|_| AttachmentGroup {
            terms: Vec::new(),
            endpoints: Vec::new(),
        })
        .collect::<Vec<_>>();
    for i in 0..k {
        groups[i % groups_count].terms.push(AttachmentTerm {
            source: Some(0),
            weight: i,
            coefficient: F128::from_raw((i as u128) * 2 + 1),
        });
    }
    let mut terms = CycleAttachments::grouped(vec![None], weights, groups, log_t).unwrap();
    terms.prepare(Some(bind)).unwrap();

    let chunk_pairs = 4096;
    let tile_pairs = 8;
    let plan =
        DenseRoundPlan::new::<true>(1 << log_t, chunk_pairs, chunk_pairs, SourceLayout::Dense)
            .unwrap();
    let preview_extra: Vec<F128> = (0..2 * chunk_pairs)
        .map(|row| F128::from_raw((row as u128).wrapping_mul(131) + 17))
        .collect();

    let mut expected = AttachmentSums::new(groups_count);
    {
        let mut round = terms.round(plan);
        let tile = round.tiles().collect::<Vec<_>>().pop().unwrap();
        tile.accumulate(
            0,
            true,
            bind,
            std::slice::from_ref(&preview_extra),
            &mut expected,
        );
    }

    let mut streamed = AttachmentSums::new(groups_count);
    let mut round = terms.round(plan);
    let tile = round.tiles().collect::<Vec<_>>().pop().unwrap();
    let mut streamer = tile.prepare_tiled_deferred(0, &mut streamed).unwrap();
    for tile_idx in 0..(chunk_pairs / tile_pairs) {
        let start = tile_idx * tile_pairs;
        let end = start + tile_pairs;
        assert_eq!(streamer.min_next_pair(), Some(start));
        assert_eq!(streamer.active_extras(end), 1);
        let mut tile_buf = [F128::zero(); 16];
        tile_buf.copy_from_slice(&preview_extra[2 * start..2 * end]);
        streamer.accumulate_tile(start, end, &[tile_buf], &mut streamed);
    }
    assert_eq!(streamer.min_next_pair(), None);
    assert_eq!(streamer.active_extras(chunk_pairs), 0);
    assert_eq!(reduce_sums(&streamed), reduce_sums(&expected));

    let (active_inspections, accumulate_cursors) = streamer.work_counts();
    assert_eq!(active_inspections, k);
    assert_eq!(accumulate_cursors, k);
}

// keep: (c) multi-extra rescheduling, empty tiles, and unaligned drain match preview accumulation
#[test]
fn deferred_tile_streamer_reschedules_multi_pair_and_multi_extra_terms() {
    let log_t = 12;
    let chunk_pairs = 1 << (log_t - 1);
    let extras_count = 3;
    let k = 96;
    let tile_pairs = 8;
    let weights = (0..k)
        .map(|i| {
            let p0 = 16 * i;
            let mut entries = vec![(2 * p0, F128::from_raw(3 + i as u128))];
            if i % 2 == 0 {
                entries.push((2 * (p0 + 3) + 1, F128::from_raw(5 + i as u128)));
            }
            let p1 = 16 * ((i + 37) % k) + 5;
            entries.push((2 * p1, F128::from_raw(11 + i as u128)));
            SparseCycleColumn::new(log_t, entries).unwrap()
        })
        .collect();
    let mut groups = (0..extras_count)
        .map(|_| AttachmentGroup {
            terms: Vec::new(),
            endpoints: Vec::new(),
        })
        .collect::<Vec<_>>();
    for i in 0..k {
        groups[i % extras_count].terms.push(AttachmentTerm {
            source: Some(i % extras_count),
            weight: i,
            coefficient: F128::from_raw(1 + (i as u128) * 3),
        });
    }
    let mut terms = CycleAttachments::grouped(
        (0..extras_count).map(|_| None).collect(),
        weights,
        groups,
        log_t,
    )
    .unwrap();
    let plan =
        DenseRoundPlan::new::<false>(1 << log_t, chunk_pairs, chunk_pairs, SourceLayout::Dense)
            .unwrap();
    let preview: Vec<Vec<F128>> = (0..extras_count)
        .map(|extra| {
            (0..2 * chunk_pairs)
                .map(|row| F128::from_raw(((extra + 1) * 997 + row * 29 + 1) as u128))
                .collect()
        })
        .collect();

    let mut expected = AttachmentSums::new(extras_count);
    {
        let mut round = terms.round(plan);
        let tile = round.tiles().collect::<Vec<_>>().pop().unwrap();
        tile.accumulate(0, false, F128::zero(), &preview, &mut expected);
    }

    let mut streamed = AttachmentSums::new(extras_count);
    let mut round = terms.round(plan);
    let tile = round.tiles().collect::<Vec<_>>().pop().unwrap();
    let mut streamer = tile.prepare_tiled_deferred(0, &mut streamed).unwrap();
    let mut occupied_tiles = 0;
    let fill_tile = |start: usize, cur: usize| -> Vec<[F128; 16]> {
        preview
            .iter()
            .map(|bank| {
                let mut buf = [F128::zero(); 16];
                buf[..2 * cur].copy_from_slice(&bank[2 * start..2 * (start + cur)]);
                buf
            })
            .collect()
    };
    for start in (0..chunk_pairs / 2).step_by(tile_pairs) {
        let end = start + tile_pairs;
        let mask = streamer.active_extras(end);
        let expected_mask = if start % 16 == 0 && start / 16 < k {
            let j = start / 16;
            (1_u64 << (j % extras_count)) | (1_u64 << ((j + k - 37) % k % extras_count))
        } else {
            0
        };
        assert_eq!(mask, expected_mask);
        if mask != 0 {
            occupied_tiles += 1;
            let bufs = fill_tile(start, tile_pairs);
            streamer.accumulate_tile(start, end, &bufs, &mut streamed);
        }
    }
    while let Some(next_pair) = streamer.min_next_pair() {
        let cur = tile_pairs.min(chunk_pairs - next_pair);
        let end = next_pair + cur;
        let j = next_pair / 16;
        let expected_mask =
            (1_u64 << (j % extras_count)) | (1_u64 << ((j + k - 37) % k % extras_count));
        assert_eq!(streamer.active_extras(end), expected_mask);
        occupied_tiles += 1;
        let bufs = fill_tile(next_pair, cur);
        streamer.accumulate_tile(next_pair, end, &bufs, &mut streamed);
    }
    assert_eq!(reduce_sums(&streamed), reduce_sums(&expected));

    let (active_inspections, accumulate_cursors) = streamer.work_counts();
    assert_eq!(accumulate_cursors, 2 * k);
    assert!(active_inspections <= 2 * accumulate_cursors + occupied_tiles);
}

// keep: (b) sparse tiles must call each active extra once, including indices beyond bit 63
#[cfg(feature = "test-utils")]
#[test]
fn deferred_extras_dispatch_exact_indices_in_order() {
    use crate::router::cycle::sources::stream_deferred_extras;
    use crate::router::lift::{source_lift_deferred_with, DeferredExtras, WordTile};
    use crate::router::shape::synthetic_router_shapes;
    use crate::source::{CycleSource, ValidatedTrace};
    use crate::synth::{SynthProfile, SyntheticTrace};
    use binary_jolt_arith::BitLinearMap;
    use std::sync::{Arc, Mutex};

    let log_t = 14;
    let pairs = 1 << (log_t - 3);
    let source = SyntheticTrace::new(SynthProfile::AllRows, log_t, 16, 37).unwrap();
    let trace = ValidatedTrace::new(Arc::new(source)).unwrap();
    let shapes = synthetic_router_shapes().unwrap();
    let point = vec![F128::from_raw(7); shapes[0].slots()];
    let zero = F128::zero();
    let one = F128::from_raw(1);
    for count in [64, 65, 512] {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&calls);
        let source = Arc::clone(trace.source());
        let callback = move |extra: usize,
                             start: usize,
                             lift: &BitLinearMap<F128>,
                             words: WordTile<'_>,
                             out: &mut [F128]| {
            record.lock().unwrap().push((start, extra));
            for (i, value) in out.iter_mut().enumerate() {
                assert_eq!(
                    words.word(0)[i],
                    lift.evaluate(source.trace_word(0, start + i))
                );
                *value = F128::from_raw((extra + start + i + 1) as u128);
            }
        };
        let (lift, _) =
            source_lift_deferred_with(&trace, &shapes, &point, count, |_| Ok(callback), |_| false)
                .unwrap();
        let extras = DeferredExtras::new(lift, vec![zero; 2]);
        let mut expected_calls = Vec::new();
        let mut expected_sums = Vec::new();
        let mut weights = Vec::new();
        let mut groups = Vec::new();
        let mut add = |extra, cycle| {
            groups.push(AttachmentGroup {
                terms: vec![AttachmentTerm {
                    source: Some(extra),
                    weight: weights.len(),
                    coefficient: one,
                }],
                endpoints: Vec::new(),
            });
            weights.push(SparseCycleColumn::new(log_t, vec![(cycle, one)]).unwrap());
            let lo = F128::from_raw((extra + cycle + 1) as u128);
            expected_sums.push([lo, lo + F128::from_raw((extra + cycle + 5) as u128)]);
        };
        for i in 0..count {
            add(i, 32 * i);
            expected_calls.push((32 * i, i));
        }
        if count == 65 {
            for (i, extra) in [64, 63, 62, 63].into_iter().enumerate() {
                add(extra, 32 * count + 8 * i);
            }
            expected_calls.extend((62..=64).map(|extra| (32 * count, extra)));
        }
        let mut sums = AttachmentSums::new(groups.len());
        let sources = (0..count).map(|_| None).collect();
        let mut terms = CycleAttachments::grouped(sources, weights, groups, log_t).unwrap();
        terms.prepare(Some(zero)).unwrap();
        terms.prepare(Some(zero)).unwrap();
        let plan =
            DenseRoundPlan::new::<true>(4 * pairs, pairs, pairs, SourceLayout::Dense).unwrap();
        let mut round = terms.round(plan);
        let tile = round.tiles().find_first(|_| true).unwrap();
        let mut streamer = tile.prepare_tiled_deferred(0, &mut sums).unwrap();
        stream_deferred_extras(
            &extras,
            &mut streamer,
            pairs,
            &mut extras.scratch(),
            &mut sums,
        );
        assert_eq!(*calls.lock().unwrap(), expected_calls);
        assert_eq!(reduce_sums(&sums), expected_sums);
    }
}
