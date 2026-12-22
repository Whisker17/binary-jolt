//! Forests checked against node tables multiplied out leaf by leaf: the
//! stored levels must equal them, a packed layer must send the same rounds
//! and children as the dense layer over them, and every round must decode
//! under jolt-sumcheck's eq-factored wire to `h_j` computed from the children.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed valid test shapes"
)]

use super::{
    pattern::PairSums, pattern_rounds, BitLeaves, LayerChildren, LayerProver, MaterializedLayer,
    ProductForest, ProductTreeError, Stage, ONE, ZERO,
};
use jolt_field::F128;
use jolt_poly::{eval_round_wire, UnivariatePoly, WireFormat};
use jolt_sumcheck::{EqFactoredRound, SumcheckDomain};
use rayon::ThreadPoolBuilder;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn element(&mut self) -> F128 {
        F128::from_raw((u128::from(self.next()) << 64) | u128::from(self.next()))
    }
}

struct Instance {
    words: Vec<u64>,
    bases: Vec<F128>,
    row_log: u32,
    column_log: u32,
}

impl Instance {
    fn random(row_log: u32, column_log: u32, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let bits = 1usize << (row_log + column_log);
        let mut words = (0..bits.div_ceil(64))
            .map(|_| rng.next())
            .collect::<Vec<_>>();
        if bits < 64 {
            words[0] &= (1 << bits) - 1;
        }
        let bases = (0..1 << row_log).map(|_| rng.element()).collect();
        Self {
            words,
            bases,
            row_log,
            column_log,
        }
    }

    fn leaves(&self) -> BitLeaves<'_> {
        BitLeaves::new(&self.words, &self.bases, self.row_log, self.column_log).unwrap()
    }

    /// Node `(z, j)` of `level`: the product of its leaves, one at a time.
    fn node(&self, level: u32, z: usize, j: usize) -> F128 {
        let rows = 1usize << level;
        (z * rows..(z + 1) * rows)
            .map(|i| {
                let bit = i + (j << self.row_log);
                if (self.words[bit / 64] >> (bit % 64)) & 1 == 1 {
                    self.bases[i]
                } else {
                    ONE
                }
            })
            .fold(ONE, |product, leaf| product * leaf)
    }

    /// The level's nodes interleaved as the children of an arity-A layer.
    fn children(&self, level: u32, arity: usize) -> Vec<F128> {
        let columns = 1usize << self.column_log;
        let parents = 1usize << (self.row_log - level) >> arity.trailing_zeros();
        let mut values = vec![ZERO; arity * columns * parents];
        for p in 0..parents {
            for j in 0..columns {
                for h in 0..arity {
                    values[arity * (j + columns * p) + h] = self.node(level, arity * p + h, j);
                }
            }
        }
        values
    }

    /// Checks every stored level of the forest over these leaves, its roots and
    /// its weighted root against products of the leaves one at a time.
    fn assert_forest(&self, arity_logs: &[u32]) {
        let (row_log, column_log) = (self.row_log, self.column_log);
        let forest = ProductForest::new(self.leaves(), arity_logs).unwrap();
        let roots = (0..1 << column_log)
            .map(|j| self.node(row_log, 0, j))
            .collect::<Vec<_>>();
        assert_eq!(forest.roots(), roots, "{arity_logs:?} c={column_log}");
        let point = vec![F128::from_raw(0x19); column_log as usize];
        let weights = (0..roots.len())
            .map(|j| eq_vertex(&point, j))
            .collect::<Vec<_>>();
        let expected = weights
            .iter()
            .zip(roots)
            .map(|(&weight, root)| weight * root)
            .sum();
        let (forest, weighted) =
            ProductForest::with_root(self.leaves(), arity_logs, &weights).unwrap();
        assert_eq!(weighted, expected);
        let layers = forest.into_layers().into_iter().rev();
        for ((layer, &arity_log), level) in layers.zip(arity_logs).zip(levels(arity_logs)) {
            match layer {
                LayerChildren::Stored(values) => {
                    assert!(level >= 4, "{arity_logs:?}: level {level} is stored");
                    assert_eq!(
                        values,
                        self.children(level, 1 << arity_log),
                        "{arity_logs:?} c={column_log} level {level}"
                    );
                }
                LayerChildren::Packed { level: packed, .. } => {
                    assert!(
                        level < 4 && packed == level,
                        "{arity_logs:?}: level {level}"
                    );
                }
            }
        }
    }

    fn assert_sparse_round_parity(
        &self,
        level: u32,
        arity_log: u32,
        point: &[F128],
        rng: &mut Rng,
    ) -> (Vec<bool>, Vec<F128>) {
        let packed = LayerChildren::Packed {
            leaves: self.leaves(),
            level,
        };
        let mut packed = LayerProver::new(packed, arity_log, point).unwrap();
        let stored = LayerChildren::Stored(self.children(level, 1 << arity_log));
        let mut stored = LayerProver::new(stored, arity_log, point).unwrap();
        let mut challenge = None;
        let mut sparse_rounds = Vec::with_capacity(point.len());
        for round in 0..point.len() {
            let claim = rng.element();
            assert_eq!(
                packed.advance(challenge, claim).unwrap().unwrap(),
                stored.advance(challenge, claim).unwrap().unwrap(),
                "level {level}, arity log {arity_log}, round {round}",
            );
            sparse_rounds.push(matches!(
                packed.stage,
                Stage::Materialized(MaterializedLayer::Sparse(_))
            ));
            let next_challenge = rng.element();
            assert!(next_challenge != ZERO && next_challenge != ONE);
            challenge = Some(next_challenge);
        }
        packed.finish(challenge.unwrap()).unwrap();
        stored.finish(challenge.unwrap()).unwrap();
        let children = packed.children().unwrap();
        assert_eq!(children, stored.children().unwrap());
        (sparse_rounds, children)
    }
}

/// `(row_log, arity_logs from the leaves up)`: the arity-four shapes of even
/// and odd r, with more and fewer than 64 rows, short trees, the all-binary
/// shape, a layer of arity four over level-three children, and successive
/// stored levels built by binary layers.
const SHAPES: [(u32, &[u32]); 11] = [
    (8, &[2, 2, 2, 2]),
    (7, &[2, 2, 2, 1]),
    (6, &[2, 2, 2]),
    (5, &[2, 2, 1]),
    (5, &[1, 1, 1, 1, 1]),
    (2, &[2]),
    (3, &[2, 1]),
    (4, &[2, 2]),
    (6, &[1, 2, 2, 1]),
    (6, &[1, 1, 1, 1, 1, 1]),
    (7, &[2, 2, 1, 1, 1]),
];

/// Column counts that give every packed level each number of pattern rounds
/// it can run, from none (0) to all four over the leaves (11).
const COLUMN_LOGS: [u32; 6] = [0, 1, 3, 5, 9, 11];

fn levels(arity_logs: &[u32]) -> Vec<u32> {
    arity_logs
        .iter()
        .scan(0, |level, &arity_log| {
            let child = *level;
            *level += arity_log;
            Some(child)
        })
        .collect()
}

#[test]
fn stored_levels_and_roots_are_leaf_products() {
    // The column counts add one stored-level tile of exactly 1024 columns.
    for (seed, (row_log, arity_logs)) in SHAPES.into_iter().enumerate() {
        for column_log in COLUMN_LOGS.into_iter().chain([10]) {
            Instance::random(row_log, column_log, seed as u64).assert_forest(arity_logs);
        }
    }
}

/// Every packed layer, with its bucketed rounds on each path, against the
/// dense layer over its multiplied-out children. Zero coordinates make some
/// rounds evaluate `h(1)` instead of `h(0)`.
#[test]
fn packed_layers_match_the_dense_layer() {
    for (seed, (row_log, arity_logs)) in SHAPES.into_iter().enumerate() {
        for column_log in COLUMN_LOGS.into_iter().chain((row_log == 2).then_some(18)) {
            let instance = Instance::random(row_log, column_log, 100 + seed as u64);
            let leaves = instance.leaves();
            let mut rng = Rng(200 + seed as u64);
            for (&arity_log, level) in arity_logs.iter().zip(levels(arity_logs)) {
                if level >= 4 {
                    continue;
                }
                let vars = (row_log + column_log - level - arity_log) as usize;
                let mut point = (0..vars).map(|_| rng.element()).collect::<Vec<_>>();
                for zero in [0, 2] {
                    if let Some(coordinate) = point.get_mut(zero) {
                        *coordinate = ZERO;
                    }
                }
                let challenges = (0..vars).map(|_| rng.element()).collect::<Vec<_>>();
                let arity = 1 << arity_log;
                let children = instance.children(level, arity);
                for pair_sums in [PairSums::Direct, PairSums::Buckets] {
                    let packed = LayerChildren::Packed { leaves, level };
                    let mut packed =
                        LayerProver::with_pair_sums(packed, arity_log, &point, pair_sums).unwrap();
                    let stored = LayerChildren::Stored(children.clone());
                    let mut dense = LayerProver::new(stored, arity_log, &point).unwrap();
                    let name = format!("{arity_logs:?} c={column_log} level {level}");
                    for (round, &challenge) in challenges.iter().enumerate() {
                        let claim = rng.element();
                        assert_eq!(
                            packed.round(claim).unwrap(),
                            dense.round(claim).unwrap(),
                            "{name} round {round} {pair_sums:?}"
                        );
                        packed.bind(challenge).unwrap();
                        dense.bind(challenge).unwrap();
                    }
                    assert_eq!(
                        packed.children().unwrap(),
                        dense.children().unwrap(),
                        "{name}"
                    );
                }
            }
        }
    }
}

#[test]
fn sparse_columns_match_dense_round_messages() {
    let row_log = 7;
    let column_log = 11;
    for (first, end) in [(0, 1536), (17, 1493), (0, 0)] {
        let mut instance = Instance::random(row_log, column_log, 3);
        for (column, rows) in instance.words.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            rows[1] = 0;
            if !(first..end).contains(&column) {
                rows[0] = 0;
            }
        }
        for level in [0, 2] {
            let arity_log = 2;
            let vars = (row_log + column_log - level - arity_log) as usize;
            let mut rng = Rng(14);
            let mut point = (0..vars).map(|_| rng.element()).collect::<Vec<_>>();
            point[0] = ZERO;
            point[5] = ONE;
            let (sparse_rounds, _) =
                instance.assert_sparse_round_parity(level, arity_log, &point, &mut rng);
            assert!(
                sparse_rounds.contains(&true),
                "columns {first}..{end}, level {level}"
            );
        }
    }

    let mut instance = Instance {
        words: vec![0; 4],
        bases: vec![ONE; 8],
        row_log: 3,
        column_log: 5,
    };
    instance.bases[7] = F128::from_raw(0x23);
    let bit = 7 + 23 * 8;
    instance.words[bit / 64] = 1 << (bit % 64);
    let point = [0x12, 0x34, 0x56, 0x78, 0x9a].map(F128::from_raw);
    let (sparse_rounds, children) = instance.assert_sparse_round_parity(2, 1, &point, &mut Rng(14));
    // The only occupied tile is [16, 32). After crossover at [8, 16),
    // odd boundary support keeps the last column pair [1, 2) sparse too.
    assert_eq!(sparse_rounds, [false, true, true, true, true]);
    assert_eq!(children[0], ONE);
    assert_ne!(children[1], ONE);

    instance.words[bit / 64] = 0;
    let (sparse_rounds, children) = instance.assert_sparse_round_parity(2, 1, &point, &mut Rng(14));
    // With empty support, the final bind restores directly into a single row.
    assert_eq!(sparse_rounds, [false, true, true, true, true]);
    assert_eq!(children, [ONE, ONE]);
}

/// `eq(point, b)` for the vertex whose bit `i` is coordinate `i`.
fn eq_vertex(point: &[F128], vertex: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(bit, &r)| if (vertex >> bit) & 1 == 1 { r } else { ONE + r })
        .fold(ONE, |product, factor| product * factor)
}

/// `sum_p eq(point, p) prod_h (V_h(p_0 = 0) + X (V_h(0) + V_h(1)))` over the
/// interleaved tables, `point[0]` being the variable X replaces.
fn round_by_definition(table: &[F128], arity: usize, point: &[F128], x: F128) -> F128 {
    (0..table.len() / arity / 2)
        .map(|rest| {
            let product = (0..arity)
                .map(|h| {
                    let low = table[arity * 2 * rest + h];
                    let high = table[arity * (2 * rest + 1) + h];
                    low + x * (low + high)
                })
                .fold(ONE, |product, factor| product * factor);
            eq_vertex(&point[1..], rest) * product
        })
        .sum()
}

/// The stored layer of a rows-and-columns instance's level-`level` children,
/// or its packed layer below level four, against the round polynomial by
/// definition: each message's coefficients after the constant decode with
/// `eval_round_wire` to `h_j`, and `h_j` passes `EqFactoredRound`'s check.
#[test]
fn rounds_decode_with_the_eq_factored_wire() {
    let packed = [1, 2].into_iter().flat_map(|arity_log| {
        (0..=3)
            .flat_map(move |level| COLUMN_LOGS.map(|column_log| (arity_log, level, column_log, 1)))
    });
    let other = [(1, 0, 0, 0), (2, 0, 0, 0), (1, 4, 3, 3), (2, 4, 14, 1)];
    let narrow = [(1, 4, 6, 3), (2, 4, 6, 2)];
    let cases = packed
        .chain(other)
        .map(|shape| (shape, false))
        .chain(narrow.map(|shape| (shape, true)));
    for (seed, ((arity_log, level, column_log, group_log), narrow)) in cases.enumerate() {
        let row_log = level + arity_log + group_log;
        let mut instance = Instance::random(row_log, column_log, 300 + seed as u64);
        if narrow {
            // Both constant and varying first children, with three identity siblings.
            for [_, constant, _, varying] in instance.words.as_chunks_mut::<4>().0 {
                *constant = 17;
                *varying &= 255;
            }
            instance.assert_forest(&[2, 2, 2, 2]);
        }
        let mut rng = Rng(400 + seed as u64);
        let arity = 1usize << arity_log;
        let vars = (row_log + column_log - level - arity_log) as usize;
        let mut point = (0..vars).map(|_| rng.element()).collect::<Vec<_>>();
        if let Some(first) = point.first_mut() {
            *first = ONE;
        }
        let crossover = pattern_rounds(level, column_log).max(1);
        if let Some(coordinate) = point.get_mut(crossover) {
            *coordinate = ZERO;
        }
        let mut table = instance.children(level, arity);
        let children = if level < 4 {
            LayerChildren::Packed {
                leaves: instance.leaves(),
                level,
            }
        } else {
            LayerChildren::Stored(table.clone())
        };
        let mut prover = LayerProver::new(children, arity_log, &point).unwrap();
        let mut claim = (0..table.len() / arity)
            .map(|p| {
                let product = table[arity * p..arity * (p + 1)]
                    .iter()
                    .fold(ONE, |product, &value| product * value);
                eq_vertex(&point, p) * product
            })
            .sum::<F128>();
        let mut bind = None;
        for round in 0..vars {
            let tau = point[round];
            let coefficients = prover.advance(bind, claim).unwrap().unwrap();
            assert_eq!(coefficients.len(), arity + 1);
            let name = format!("arity {arity} level {level} round {round}");
            for x in (0..=arity as u128 + 1)
                .map(F128::from_raw)
                .chain([rng.element()])
            {
                assert_eq!(
                    eval_round_wire(WireFormat::EqFactored { tau }, &coefficients[1..], claim, x),
                    round_by_definition(&table, arity, &point[round..], x),
                    "{name} at {x:?}"
                );
            }
            let quotient = UnivariatePoly::new(coefficients);
            EqFactoredRound { tau }
                .check_round_sum(round, claim, &quotient)
                .unwrap();
            let challenge = match round {
                0 => ZERO,
                1 => ONE,
                _ => rng.element(),
            };
            claim = quotient.evaluate(challenge);
            table = table
                .chunks_exact(2 * arity)
                .flat_map(|pair| {
                    let (low, high) = pair.split_at(arity);
                    low.iter()
                        .zip(high)
                        .map(|(&low, &high)| low + challenge * (low + high))
                        .collect::<Vec<_>>()
                })
                .collect();
            bind = Some(challenge);
        }
        assert_eq!(prover.advance(bind, claim).unwrap(), None);
        assert!(matches!(
            prover.advance(Some(ONE), claim),
            Err(ProductTreeError::Bound)
        ));
        assert_eq!(
            prover.children().unwrap(),
            table,
            "arity {arity} level {level}"
        );
    }
}

// keep: the stream layout is the only reader of the transposed bits; this
// pins it, and the nonzero column bands, to the raw column-major bits.
/// Every block's stream window equals the block's bits read from the
/// column-major table, and each parent group's nonzero band covers exactly
/// its source word's nonzero column tiles. The shapes span tables of fewer
/// than 64 rows, several cache-line tasks of rows and several column bands.
/// On the smaller shapes, the stored levels and the sparse rounds of the
/// packed layers over these banded leaves match the leaf products and the
/// dense layer.
#[test]
fn block_streams_match_the_column_major_bits() {
    for (row_log, column_log, level) in [
        (2, 3, 0),
        (5, 9, 1),
        (10, 7, 0),
        (10, 13, 0),
        (11, 9, 2),
        (9, 12, 3),
    ] {
        let mut instance = Instance::random(row_log, column_log, 500 + u64::from(row_log));
        let rows = 1usize << row_log;
        let columns = 1usize << column_log;
        // Clear the columns outside a middle band and every row of one
        // 64-row word, so bands are proper and some groups are empty.
        for column in 0..columns {
            for row in 0..rows {
                if column < columns / 5 || column >= columns - columns / 3 || (row >> 6) == 1 {
                    let bit = row + (column << row_log);
                    instance.words[bit / 64] &= !(1 << (bit % 64));
                }
            }
        }
        let leaves = instance.leaves();
        let streams = leaves.block_streams(level);
        let bits = 1usize << level;
        let per_word = 64 / bits;
        for z in 0..rows >> level {
            for j in 0..columns {
                assert_eq!(
                    streams.pattern(z, j, 1),
                    leaves.block(level, z, j),
                    "r={row_log} c={column_log} level {level} block {z} column {j}"
                );
            }
            let tile_rows = (z * bits / 64 * 64)..((z * bits / 64 + 1) * 64).min(rows);
            let live = (0..columns)
                .filter(|&j| tile_rows.clone().any(|row| leaves.block(0, row, j) == 1))
                .collect::<Vec<_>>();
            let group_live = (0..columns).any(|j| leaves.block(level, z, j) != 0);
            let expected = match (live.first(), live.last()) {
                (Some(&first), Some(&last)) if group_live => {
                    first / per_word * per_word..((last / per_word + 1) * per_word).min(columns)
                }
                _ => 0..0,
            };
            assert_eq!(
                streams.nonzero_columns(z, 1),
                expected,
                "r={row_log} c={column_log} level {level} block {z}"
            );
        }
        if row_log + column_log > 17 {
            continue;
        }
        let mut arity_logs = vec![2; row_log as usize / 2];
        if row_log % 2 == 1 {
            arity_logs.push(1);
        }
        instance.assert_forest(&arity_logs);
        let mut rng = Rng(600 + u64::from(row_log));
        for packed in [0, 2].into_iter().filter(|packed| packed + 2 <= row_log) {
            let vars = (row_log + column_log - packed - 2) as usize;
            let point = (0..vars).map(|_| rng.element()).collect::<Vec<_>>();
            let _ = instance.assert_sparse_round_parity(packed, 2, &point, &mut rng);
        }
    }
}

// keep: (c) interior zero holes, 4-bit crossed-endpoint LUTs, and odd sparse
// column boundaries must stay bit-identical to the dense stored layer.
#[test]
fn interior_zero_holes_luts_and_odd_sparse_boundaries_match_dense() {
    let row_log = 6;
    let column_log = 12;
    let mut instance = Instance::random(row_log, column_log, 777);
    let columns = 1usize << column_log;
    for col in 0..columns {
        let keep_low = (64..256).contains(&col) || (3008..3200).contains(&col);
        let keep_high = (192..320).contains(&col);
        if !keep_low {
            instance.words[col] &= !0x0000_0000_ffff_ffff;
        }
        if !keep_high {
            instance.words[col] &= 0x0000_0000_ffff_ffff;
        }
    }
    for (level, arity_log) in [(0, 2), (2, 2), (2, 1), (1, 1)] {
        let vars = (row_log + column_log - level - arity_log) as usize;
        let mut rng = Rng(888 + u64::from(level) * 17 + u64::from(arity_log));
        let mut point = (0..vars).map(|_| rng.element()).collect::<Vec<_>>();
        point[0] = ZERO;
        point[2] = ONE;
        let (sparse_rounds, _) =
            instance.assert_sparse_round_parity(level, arity_log, &point, &mut rng);
        let crossover = pattern_rounds(level, column_log);
        let post_column_rounds = column_log as usize - crossover;
        assert!(
            sparse_rounds[crossover..crossover + post_column_rounds]
                .iter()
                .all(|&sparse| sparse),
            "level {level} arity_log {arity_log}: expected all post-crossover column rounds sparse"
        );
    }
}

// keep: (c) Two successive byte-table binds agree with explicit leaf products,
// including a Boolean endpoint, empty bands, and multiple row groups.
#[test]
fn split_byte_rounds_match_dense() {
    let mut rng = Rng(705);
    for (level, log_arity, log_columns) in [(0, 2, 21), (2, 1, 19), (3, 2, 18)] {
        let group_log = u32::from(level == 2);
        let mut input = Instance::random(level + log_arity + group_log, log_columns, rng.next());
        if level != 0 {
            let end = input.words.len() / 2 + 1;
            input.words[end..].fill(0);
        }
        let mut point = (0..log_columns + group_log)
            .map(|_| rng.element())
            .collect::<Vec<_>>();
        let split = pattern_rounds(level, log_columns);
        point[split] = ZERO;
        let (sparse, _) = input.assert_sparse_round_parity(level, log_arity, &point, &mut rng);
        if level != 0 {
            assert!(!sparse[split] && sparse[split + 1]);
        }
    }
}

// keep: (c) omitted zero-tail words match full zero-padded tables across column and word boundaries.
#[test]
fn truncated_zero_tail_matches_full_words() {
    for (row_log, column_log, arity_logs, live_words) in [
        (3, 5, &[2, 1][..], 1),
        (5, 9, &[2, 2, 1][..], 73),
        (7, 10, &[2, 2, 2, 1][..], 1031),
        (8, 9, &[2, 2, 2, 2][..], 1025),
        (8, 9, &[2, 2, 2, 2][..], 0),
    ] {
        let mut full = Instance::random(row_log, column_log, 900 + u64::from(row_log));
        full.words[live_words..].fill(0);
        let trimmed =
            BitLeaves::new(&full.words[..live_words], &full.bases, row_log, column_log).unwrap();
        let padded = full.leaves();
        let trimmed_forest = ProductForest::new(trimmed, arity_logs).unwrap();
        let padded_forest = ProductForest::new(padded, arity_logs).unwrap();
        assert_eq!(trimmed_forest.roots(), padded_forest.roots());
        let mut rng = Rng(950 + u64::from(row_log));
        let vars = (row_log + column_log - 2) as usize;
        let point = (0..vars).map(|_| rng.element()).collect::<Vec<_>>();
        let mut a = LayerProver::new(
            LayerChildren::Packed {
                leaves: trimmed,
                level: 0,
            },
            2,
            &point,
        )
        .unwrap();
        let mut b = LayerProver::new(
            LayerChildren::Packed {
                leaves: padded,
                level: 0,
            },
            2,
            &point,
        )
        .unwrap();
        let mut bind = None;
        for _ in 0..vars {
            let claim = rng.element();
            assert_eq!(
                a.advance(bind, claim).unwrap(),
                b.advance(bind, claim).unwrap()
            );
            bind = Some(rng.element());
        }
        a.finish(bind.unwrap()).unwrap();
        b.finish(bind.unwrap()).unwrap();
        assert_eq!(a.children().unwrap(), b.children().unwrap());
        let overlong = vec![0; full.words.len() + 1];
        assert!(matches!(
            BitLeaves::new(&overlong, &full.bases, row_log, column_log),
            Err(ProductTreeError::Words { .. })
        ));
    }
}

#[test]
fn empty_prefix_rejects_unrepresentable_forest_allocations() {
    let two_bases = [ONE; 2];
    let leaves = BitLeaves::new(&[], &two_bases, 1, 62).unwrap();
    assert!(matches!(
        ProductForest::new(leaves, &[1]),
        Err(ProductTreeError::TableShape { vars: 62 })
    ));
    let bases_32 = [ONE; 32];
    let leaves = BitLeaves::new(&[], &bases_32, 5, 58).unwrap();
    assert!(matches!(
        ProductForest::new(leaves, &[2, 2, 1]),
        Err(ProductTreeError::TableShape { vars: 58 })
    ));
}

// keep: (c) Deferred word expansion must preserve all messages and the final children.
#[test]
fn compact_word_layer_matches_stored_children() {
    let mut input = Instance::random(8, 10, 317);
    for row in input.words.as_chunks_mut::<4>().0 {
        row[1] &= 0xff;
    }
    input.words.truncate(3971);
    let leaves = input.leaves();
    let arities = [2; 4];
    let (_, bank) = ProductForest::prepare(leaves, &arities, true).unwrap();
    let mut rng = Rng(42);
    let point = (0..12).map(|_| rng.element()).collect::<Vec<_>>();
    let mut compact = LayerProver::from_words(bank.unwrap(), 2, &point).unwrap();
    let stored = ProductForest::new(leaves, &arities)
        .unwrap()
        .into_layers()
        .remove(1);
    let mut dense = LayerProver::new(stored, 2, &point).unwrap();
    let mut bind = None;
    for _ in &point {
        let claim = rng.element();
        assert_eq!(
            compact.advance(bind, claim).unwrap(),
            dense.advance(bind, claim).unwrap()
        );
        bind = Some(rng.element());
    }
    compact.finish(bind.unwrap()).unwrap();
    dense.finish(bind.unwrap()).unwrap();
    assert_eq!(compact.children().unwrap(), dense.children().unwrap());
}

// keep: (c) Mixed repeated and distinct groups agree with the full table through the high column bind.
#[test]
fn repeated_column_halves_match_explicit_children() {
    let mut input = Instance::random(8, 14, 923);
    for row in input.words[1 << 14..1 << 15].as_chunks_mut::<4>().0 {
        row[0] = 0;
    }
    let (lo, hi) = input.words.split_at_mut(1 << 15);
    for (a, b) in lo.as_chunks::<4>().0.iter().zip(hi.as_chunks_mut::<4>().0) {
        b[..3].copy_from_slice(&a[..3]);
        b[3] = 0;
    }
    hi[hi.len() - 2] ^= 1;
    let mut rng = Rng(42);
    for level in [0, 2] {
        let mut point = (0..20 - level).map(|_| rng.element()).collect::<Vec<_>>();
        point[13] = ONE;
        let (sparse, _) = input.assert_sparse_round_parity(level, 2, &point, &mut rng);
        assert!(sparse.contains(&true));
    }
    // Four groups suffice to parallelize sparse binds in a two-thread pool.
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(|| {
        let (_, bank) = ProductForest::prepare(input.leaves(), &[2; 4], true).unwrap();
        let point = (0..16).map(|_| rng.element()).collect::<Vec<_>>();
        let mut compact = LayerProver::from_words(bank.unwrap(), 2, &point).unwrap();
        let stored = LayerChildren::Stored(input.children(4, 4));
        let mut dense = LayerProver::new(stored, 2, &point).unwrap();
        let mut bind = None;
        for round in 0..point.len() {
            let claim = rng.element();
            assert_eq!(
                compact.advance(bind, claim).unwrap(),
                dense.advance(bind, claim).unwrap()
            );
            if round == 1 {
                assert!(matches!(
                    compact.stage,
                    Stage::Materialized(MaterializedLayer::Sparse(_))
                ));
            }
            bind = Some(rng.element());
        }
        compact.finish(bind.unwrap()).unwrap();
        dense.finish(bind.unwrap()).unwrap();
        assert_eq!(compact.children().unwrap(), dense.children().unwrap());
    });
}
