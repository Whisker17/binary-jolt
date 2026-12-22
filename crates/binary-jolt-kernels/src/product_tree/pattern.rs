use super::{
    add_evals,
    dense::DenseLayer,
    leaves::BlockStreams,
    mul_four, pair_evals, pattern_rounds, product_evals, quadratic_nodes,
    sparse::{constant_evals, project_columns, ColumnWeights, SparseColumns},
    BitLeaves, Endpoint, MaterializedLayer, ProductTreeError, RoundSums, ONE, TABLE_LOG, ZERO,
};
use crate::round::eq::eq_table;
use crate::simd::{self, Sums as LaneSums};
use jolt_field::{Field, F128};
use rayon::prelude::*;
use std::ops::Range;

/// A layer over level-l children while its first rounds bind column
/// variables. Child `(z, j)` is the product over the `2^l` rows of block z
/// in column j, so after t such rounds the bound child
/// `sum_b eq(rho, b) V(z, b + 2^t j')` depends only on z and the pattern of
/// the block's bits in those `2^t` columns: each block keeps one table of
/// `2^(2^(l + t))` values and the bits stay packed, regrouped by block.
/// Round t reads the tables of t bound rounds. It runs while those have at
/// most `2^(2^TABLE_LOG)` entries and no more than the `C / 2^t` bound
/// children of the block they stand for: `TABLE_LOG + 1 - l` rounds once
/// `C >= 2^(2^TABLE_LOG + TABLE_LOG - l)`, fewer below. On long rows
/// another round uses two byte tables instead of one 16-bit table.
pub(super) struct PatternRounds<'a> {
    leaves: BitLeaves<'a>,
    workspace: PatternWorkspace,
    level: u32,
    arity: usize,
    rounds: usize,
    active: Option<Vec<Range<usize>>>,
    repeated: Vec<bool>,
    pair_sums: PairSums,
    bound: usize,
    /// `eq(r_(t+1..c), b)` over the column blocks of round t, folded after
    /// each bind.
    column_weights: ColumnWeights,
    /// `eq` over the parent-group coordinates, shared by every pattern round.
    group_weights: Vec<F128>,
}

/// Each packed layer keeps one transposed bit table and two alternating
/// pattern tables, each sized for its last use. The dense stage takes
/// over at the crossover and drops this workspace.
struct PatternWorkspace {
    streams: Option<BlockStreams>,
    tables: Vec<F128>,
    scratch: Vec<F128>,
}

impl PatternWorkspace {
    fn new(leaves: &BitLeaves<'_>, level: u32, rounds: usize) -> Self {
        let streams = (rounds != 0).then(|| leaves.block_streams(level));
        let _span = tracing::info_span!("bitz.product_tree_patterns", level).entered();
        let last = rounds.saturating_sub(1);
        let blocks = leaves.rows() >> level;
        let capacity = |bound| blocks << pattern_bits(level, bound);
        let entries = 1 << pattern_bits(level, 0);
        // Reserved zeroed, so neither the fill below nor later binds touch
        // memory serially.
        let mut tables = F128::zeroed_vec(capacity(last & !1));
        tables.truncate(blocks * entries);
        tables
            .par_chunks_exact_mut(entries)
            .enumerate()
            .for_each(|(block, table)| leaves.subset_products(level, block, table));
        Self {
            streams,
            tables,
            scratch: if last > 0 {
                Vec::with_capacity(capacity((last - 1) | 1))
            } else {
                Vec::new()
            },
        }
    }

    /// Split a table into its two contributions to a bind. With two binds
    /// the four byte positions select from low, high, low', high' in order.
    fn split(&mut self, challenge: F128, second: bool) {
        let entries = self.tables.len();
        let scale = |low: &mut [F128], high: &mut [F128]| {
            low.par_chunks_mut(1024)
                .zip(high.par_chunks_mut(1024))
                .for_each(|(low, high)| simd::split(low, high, challenge));
        };
        if second {
            for bank in [&mut self.tables, &mut self.scratch] {
                bank.resize(2 * entries, ZERO);
                let (low, high) = bank.split_at_mut(entries);
                scale(low, high);
            }
        } else {
            self.scratch.clear();
            self.scratch.resize(entries, ZERO);
            scale(&mut self.tables, &mut self.scratch);
        }
    }

    fn bind(&mut self, width: usize, challenge: F128) {
        let entries = 1 << width;
        self.scratch.resize(self.tables.len() * entries, ZERO);
        self.scratch
            .par_chunks_exact_mut(entries * entries)
            .zip(self.tables.par_chunks_exact(entries))
            .with_min_len(16)
            .for_each(|(out, table)| {
                // The two halves use the same scalar products, even when
                // both halves select the same pattern.
                let mut scaled = [ZERO; 16];
                let mut lows = [ZERO; 16];
                lows[..entries].copy_from_slice(table);
                simd::split(&mut lows[..entries], &mut scaled[..entries], challenge);
                for (row, &high) in out.chunks_exact_mut(entries).zip(&scaled) {
                    row.fill(high);
                    simd::xor_assign(row, &lows[..entries]);
                }
            });
        std::mem::swap(&mut self.tables, &mut self.scratch);
    }
}

impl<'a> PatternRounds<'a> {
    pub(super) fn new(
        leaves: BitLeaves<'a>,
        level: u32,
        arity: usize,
        point: &[F128],
        pair_sums: PairSums,
    ) -> Result<Self, ProductTreeError> {
        if level > TABLE_LOG {
            return Err(ProductTreeError::Level { level });
        }
        let column_log = leaves.column_log() as usize;
        let rounds = pattern_rounds(level, leaves.column_log());
        let arity_log = arity.trailing_zeros();
        let vars = leaves
            .row_log()
            .checked_sub(arity_log + level)
            .map(|group_log| group_log + leaves.column_log());
        if vars.map(|vars| vars as usize) != Some(point.len()) {
            return Err(ProductTreeError::TableShape { vars: point.len() });
        }
        let mut pattern = Self {
            leaves,
            workspace: PatternWorkspace::new(&leaves, level, rounds),
            level,
            arity,
            // On shorter rows the extra split leaves small, separately
            // allocated group buffers resident well after the sparse folds.
            rounds: rounds + usize::from(rounds > 0 && column_log >= rounds + 17),
            active: None,
            repeated: Vec::new(),
            pair_sums,
            bound: 0,
            column_weights: ColumnWeights::default(),
            group_weights: Vec::new(),
        };
        if rounds > 0 {
            pattern.group_weights = eq_table(point.get(column_log..).unwrap_or_default(), None);
            if let Some(streams) = &pattern.workspace.streams {
                let groups = pattern.group_weights.len();
                let (active, repeated): (Vec<_>, Vec<_>) = (0..groups)
                    .into_par_iter()
                    .map(|group| {
                        let first = group * arity;
                        let range = streams.group_nonzero_columns(first, arity);
                        if !range.is_empty() && streams.repeats_half(first, arity) {
                            (0..range.end - leaves.columns() / 2, true)
                        } else {
                            (range, false)
                        }
                    })
                    .unzip();
                pattern.repeated = repeated;
                let full = groups * leaves.columns();
                let retained = active.iter().map(Range::len).sum::<usize>();
                if retained <= full - full.div_ceil(8) {
                    pattern.active = Some(active);
                }
            }
            pattern.column_weights = ColumnWeights::new(
                eq_table(point.get(1..column_log).unwrap_or_default(), None),
                pattern.repeated.contains(&true),
            );
        }
        Ok(pattern)
    }

    pub(super) const fn is_done(&self) -> bool {
        self.bound == self.rounds
    }

    const fn pattern_bits(&self, bound: usize) -> usize {
        pattern_bits(self.level, bound)
    }

    fn weights(&self, group: usize) -> &[F128] {
        self.column_weights.get(self.repeated[group])
    }

    /// Per child h of parent group z, the pattern of its block's bits in
    /// `count` columns from `first`; `A` is the layer's arity.
    #[inline(always)]
    fn patterns_of<const A: usize>(&self, z: usize, first: usize, count: usize) -> [usize; A] {
        let first_block = A * z;
        match &self.workspace.streams {
            Some(streams) => {
                std::array::from_fn(|h| streams.pattern(first_block + h, first, count))
            }
            None => std::array::from_fn(|h| self.leaves.block(self.level, first_block + h, first)),
        }
    }

    /// Each stream word supplies 4 to 32 pairs. A run starts on a whole
    /// word and only the last word of a short table can be partial.
    #[inline(always)]
    fn visit_pairs<const A: usize>(
        &self,
        z: usize,
        runs: &[Range<usize>],
        bits: usize,
        mut visit: impl FnMut([usize; A], F128),
    ) {
        let Some(streams) = &self.workspace.streams else {
            return;
        };
        let width = 2 * bits;
        let per_word = 64 / width;
        let mask = (1u64 << width) - 1;
        for run in runs {
            let first = run.start / per_word;
            for (i, weights) in self.weights(z)[run.clone()].chunks(per_word).enumerate() {
                let words = streams.group_words::<A>(z, first + i);
                for (j, &weight) in weights.iter().enumerate() {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "each pair has at most 16 bits"
                    )]
                    let patterns = words.map(|word| ((word >> (j * width)) & mask) as usize);
                    visit(patterns, weight);
                }
            }
        }
    }

    /// The round's sums without the bound equality prefix, as
    /// [`product_evals`] orders them.
    pub(super) fn round(&self, endpoint: Endpoint) -> Result<[F128; 4], ProductTreeError> {
        let _span = tracing::info_span!("bitz.product_tree_patterns", level = self.level).entered();
        if self.is_done() {
            return Err(ProductTreeError::Bound);
        }
        let arity = self.arity;
        let entries = 1 << self.pattern_bits(self.bound).min(8);

        let pairs_per_word = 32 >> (self.level as usize + self.bound);
        let prefixes = self.column_weights.prefixes();
        let sums = self.sums();
        let evals = self
            .workspace
            .tables
            .par_chunks_exact(arity * entries)
            .zip(&self.group_weights)
            .enumerate()
            .map_init(
                || (None, Vec::<Range<usize>>::new()),
                |(scratch, runs), (z, (tables, &group_weight))| {
                    let repeated = self.repeated[z];
                    let total_pairs = self.column_weights.get(repeated).len();
                    let sparse_weights = &prefixes[usize::from(repeated)];
                    runs.clear();
                    let mut visited_weight = ZERO;
                    let mut active_pairs = 0usize;
                    if let Some(streams) = &self.workspace.streams {
                        streams.for_each_nonzero_pair_run(
                            z * arity,
                            arity,
                            total_pairs,
                            pairs_per_word,
                            |run| {
                                visited_weight += sparse_weights.inside(&run);
                                active_pairs += run.len();
                                runs.push(run);
                            },
                        );
                    } else {
                        visited_weight = ONE;
                        active_pairs = total_pairs;
                        runs.push(0..total_pairs);
                    }
                    let omitted = ONE + visited_weight;
                    let padding = constant_evals(arity, omitted * group_weight);
                    if active_pairs == 0 {
                        return padding;
                    }
                    let live = match sums {
                        Sums::Direct if arity == 2 => self
                            .direct_evals::<2>(z, tables, runs, active_pairs, endpoint)
                            .scaled_of::<2>(group_weight),
                        Sums::Direct => self
                            .direct_evals::<4>(z, tables, runs, active_pairs, endpoint)
                            .scaled_of::<4>(group_weight),
                        Sums::Buckets => self
                            .bucket_evals(z, runs, endpoint)
                            .map(|eval| eval * group_weight),
                        Sums::HalfBuckets
                            if self.pair_sums == PairSums::Threshold
                                && active_pairs < HALF_PATTERNS =>
                        {
                            self.direct_evals::<4>(z, tables, runs, active_pairs, endpoint)
                                .scaled_of::<4>(group_weight)
                        }
                        Sums::HalfBuckets => self
                            .half_bucket_evals(
                                z,
                                tables,
                                runs,
                                endpoint,
                                scratch.get_or_insert_with(HalfBucketScratch::new),
                            )
                            .map(|eval| eval * group_weight),
                    };
                    add_evals(live, padding)
                },
            )
            .reduce(|| [ZERO; 4], add_evals);
        Ok(evals)
    }

    /// How this round sums its column pairs. Only the first two rounds over
    /// leaf children have buckets small enough to pay off: round 0 has `4^A`
    /// patterns per group, and round 1 at arity four has `2^8` per pair of
    /// rows (see [`Self::half_bucket_evals`]).
    fn sums(&self) -> Sums {
        let pairs = self.column_weights.get(false).len();
        let (sums, buckets) = match (self.level, self.bound, self.arity) {
            (0, 0, arity) => (Sums::Buckets, (1 << (2 * arity)) >> BUCKET_THRESHOLD_LOG),
            (0, 1, 4) => (Sums::HalfBuckets, HALF_PATTERNS),
            _ => return Sums::Direct,
        };
        match self.pair_sums {
            PairSums::Threshold if pairs >= buckets => sums,
            PairSums::Buckets => sums,
            PairSums::Threshold | PairSums::Direct => Sums::Direct,
        }
    }

    /// Group z's round sums at arity `A`, one product per column pair. For
    /// `pattern_bits <= 4` and enough active pairs, precomputes 256-entry
    /// crossed-endpoint LUTs `P(i, j) = T_a[i] * T_b[j]` per pair of rows so
    /// each column pair needs zero general muls for the quadratic factors.
    #[inline(always)]
    fn direct_evals<const A: usize>(
        &self,
        z: usize,
        tables: &[F128],
        runs: &[Range<usize>],
        active_pairs: usize,
        endpoint: Endpoint,
    ) -> RoundSums {
        let bits = self.pattern_bits(self.bound);
        let entries = 1 << bits;
        if bits <= 4 && active_pairs >= (entries * entries) / 3 {
            return self.direct_evals_lut::<A>(z, tables, runs, bits, endpoint);
        }
        if bits == 8 {
            return self.byte_evals::<A, 1>(z, tables, runs, endpoint);
        }
        if bits == 16 {
            return self.byte_evals::<A, 2>(z, tables, runs, endpoint);
        }
        let tables: [&[F128]; A] = std::array::from_fn(|h| &tables[h * entries..][..entries]);
        let mut sums = RoundSums::default();
        self.visit_pairs::<A>(z, runs, bits, |pair, weight| {
            if pair == [0; A] {
                sums.add_one(weight);
                return;
            }
            let values: [F128; A] = std::array::from_fn(|h| tables[h][pair[h] & (entries - 1)]);
            let slopes: [F128; A] = std::array::from_fn(|h| values[h] + tables[h][pair[h] >> bits]);
            sums.add_of::<A>(weight, product_evals(&values, &slopes, endpoint));
        });
        sums
    }

    /// Four byte pairs per word, or two pairs of two-byte lookups after
    /// the first split. Both endpoints of every lane come from the same word.
    #[inline(always)]
    fn byte_evals<const A: usize, const N: usize>(
        &self,
        z: usize,
        tables: &[F128],
        runs: &[Range<usize>],
        endpoint: Endpoint,
    ) -> RoundSums {
        let mut sums = RoundSums::default();
        let Some(streams) = &self.workspace.streams else {
            return sums;
        };
        let lows = tables.as_chunks::<256>().0;
        let highs = self.workspace.scratch.as_chunks::<256>().0;
        let lanes: [_; A] = std::array::from_fn(|h| {
            let high = if N == 2 { &highs[z * A + h] } else { &lows[h] };
            (&lows[h], high)
        });
        for run in runs {
            let first = run.start / (4 / N);
            for (word, weights) in self.weights(z)[run.clone()].chunks_exact(4 / N).enumerate() {
                let bytes = streams
                    .group_words::<A>(z, first + word)
                    .map(u64::to_le_bytes);
                let row = |i: usize| -> [F128; A] {
                    std::array::from_fn(|h| {
                        let low = lanes[h].0[usize::from(bytes[h][N * i])];
                        if N == 2 {
                            low + lanes[h].1[usize::from(bytes[h][N * i + 1])]
                        } else {
                            low
                        }
                    })
                };
                for (i, &weight) in weights.iter().enumerate() {
                    let low = row(2 * i);
                    let high = row(2 * i + 1);
                    let slopes = simd::xor(low, high);
                    sums.add_of::<A>(weight, product_evals(&low, &slopes, endpoint));
                }
            }
        }
        sums
    }

    #[inline(never)]
    fn direct_evals_lut<const A: usize>(
        &self,
        z: usize,
        tables: &[F128],
        runs: &[Range<usize>],
        bits: usize,
        endpoint: Endpoint,
    ) -> RoundSums {
        let entries = 1 << bits;
        let lut = |i| {
            build_pair_lut(
                &tables[i * entries..][..entries],
                &tables[(i + 1) * entries..][..entries],
                bits,
            )
        };
        let left = lut(0usize);
        let mut sums = RoundSums::default();
        if A == 2 {
            self.visit_pairs::<2>(z, runs, bits, |[a, b], weight| {
                let nodes = quadratic_nodes(lut_coefficients(&left, bits, a, b), endpoint);
                sums.add_of::<2>(weight, nodes);
            });
        } else if bits == 4 {
            let right = lut(2);
            let Some(streams) = &self.workspace.streams else {
                return sums;
            };
            // Each byte contains both endpoints. Keep the four-bit masks
            // constant and the unreduced sums live across the eight pairs.
            for run in runs {
                let first = run.start / 8;
                for (word, weights) in self.weights(z)[run.clone()].chunks(8).enumerate() {
                    let bytes = streams
                        .group_words::<4>(z, first + word)
                        .map(u64::to_le_bytes);
                    for (i, &weight) in weights.iter().enumerate() {
                        let [a, b, c, d] = bytes.map(|lane| usize::from(lane[i]));
                        let [low, high] = lut_nodes(&left, &right, 4, [a, b, c, d], endpoint);
                        sums.add_of::<4>(weight, mul_four(low, high));
                    }
                }
            }
        } else {
            let right = lut(2);
            self.visit_pairs::<4>(z, runs, bits, |[a, b, c, d], weight| {
                if a | b | c | d == 0 {
                    sums.add_one(weight);
                    return;
                }
                let [low, high] = lut_nodes(&left, &right, bits, [a, b, c, d], endpoint);
                sums.add_of::<4>(weight, mul_four(low, high));
            });
        }
        sums
    }

    /// Pack eight bucket indices at once. The first round combines four
    /// two-bit lanes per byte. The second combines two nibbles per byte.
    fn visit_bytes<const WIDTH: usize>(
        &self,
        group: usize,
        runs: &[Range<usize>],
        mut visit: impl FnMut(usize, F128),
    ) {
        let Some(streams) = &self.workspace.streams else {
            return;
        };
        let pairs = 32 / WIDTH;
        const NIBBLES: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        const TWOS: u64 = 0x0303_0303_0303_0303;
        for run in runs {
            let first = run.start / pairs;
            for (i, weights) in self.weights(group)[run.clone()]
                .chunks_exact(pairs)
                .enumerate()
            {
                let [a, b, c, d] = streams.group_words::<4>(group, first + i);
                for j in 0..(4 / WIDTH) {
                    let shift = j * 2 * WIDTH;
                    let [a, b, c, d] = [a, b, c, d].map(|x| x >> shift);
                    let (low, high) = if WIDTH == 1 {
                        (
                            (a & TWOS) | ((b & TWOS) << 2) | ((c & TWOS) << 4) | ((d & TWOS) << 6),
                            0,
                        )
                    } else {
                        (
                            (c & NIBBLES) | ((d & NIBBLES) << 4),
                            (a & NIBBLES) | ((b & NIBBLES) << 4),
                        )
                    };
                    let low = low.to_le_bytes();
                    let high = high.to_le_bytes();
                    for k in 0..8 {
                        let key = usize::from(u16::from_le_bytes([low[k], high[k]]));
                        visit(key, weights[k * (4 / WIDTH) + j]);
                    }
                }
            }
        }
    }

    /// Group z's evaluations in round 0 over leaf children, where a column
    /// pair's product depends only on the `2A` bits of its rows. The column
    /// weights are summed into one bucket per bit pattern, row h's pair at
    /// bits `2h` and `2h + 1`, and each evaluation contracts the buckets one
    /// row at a time, so a group costs about two products per bucket instead
    /// of a product per column pair.
    fn bucket_evals(&self, z: usize, runs: &[Range<usize>], endpoint: Endpoint) -> [F128; 4] {
        let arity = self.arity;
        let mut buckets = [ZERO; 1 << 8];
        let buckets = &mut buckets[..1 << (2 * arity)];
        if arity == 2 {
            self.visit_pairs::<2>(z, runs, 1, |[a, b], weight| {
                buckets[a | b << 2] += weight;
            });
        } else if self.column_weights.get(false).len() >= 32 {
            self.visit_bytes::<1>(z, runs, |key, weight| buckets[key] += weight);
        } else {
            self.visit_pairs::<4>(z, runs, 1, |[a, b, c, d], weight| {
                buckets[a | b << 2 | c << 4 | d << 6] += weight;
            });
        }
        let bases = &self.leaves.bases()[arity * z..arity * (z + 1)];
        let mut evals = [ZERO; 4];
        let points = [
            Evaluation::Endpoint(endpoint),
            Evaluation::Leading,
            Evaluation::Two,
            Evaluation::Three,
        ];
        for (eval, point) in evals.iter_mut().zip(points).take(arity) {
            let mut table = [ZERO; 1 << 8];
            let table = &mut table[..buckets.len()];
            table.copy_from_slice(buckets);
            for (h, &base) in bases.iter().enumerate().rev() {
                contract_row(&mut table[..4 << (2 * h)], base, point);
            }
            *eval = table[0];
        }
        evals
    }

    /// Group z's evaluations in round 1 over leaf children at arity four. A
    /// column pair's factor for row h depends only on the row's 4 bits in the
    /// pair's columns, so the [`pair_evals`] of rows 0, 1 and of rows 2, 3
    /// each depend only on 8 bits. The column weights times the high pair's
    /// evaluations are summed into one bucket per pattern of the low pair,
    /// and each bucket is then multiplied by the low pair's evaluations: four
    /// fused products per column pair instead of ten products and four fused
    /// ones, plus a fixed cost of about ten products per pattern.
    fn half_bucket_evals(
        &self,
        z: usize,
        tables: &[F128],
        runs: &[Range<usize>],
        endpoint: Endpoint,
        scratch: &mut HalfBucketScratch,
    ) -> [F128; 4] {
        let entries = 1 << self.pattern_bits(1);
        // Row h's pair is `low | high << 2` (two columns each), and a half's
        // pattern puts its second row's pair at bit 4.
        let half = |tables: &[F128], pattern: usize| {
            let (first, second) = tables.split_at(entries);
            let values = [first[pattern & 3], second[(pattern >> 4) & 3]];
            let slopes = [
                values[0] + first[(pattern >> 2) & 3],
                values[1] + second[pattern >> 6],
            ];
            pair_evals(values, slopes, endpoint)
        };
        let (low, high) = tables.split_at(2 * entries);
        let HalfBucketScratch {
            highs,
            buckets,
            joint,
        } = scratch;
        for (pattern, value) in highs.iter_mut().enumerate() {
            *value = half(high, pattern);
        }
        buckets.fill(LaneSums::default());
        // Once the pairs outnumber all joint patterns, sum their weights
        // before multiplying by the four high evaluations. Each low pattern
        // then contracts a contiguous row of the joint table.
        let mut add = |lo: usize, hi: usize, weight| {
            buckets[lo].fmadd::<4>(highs[hi], [weight; 4]);
        };
        if runs.iter().map(Range::len).sum::<usize>() >= HALF_PATTERNS * HALF_PATTERNS {
            joint.clear();
            joint.resize(HALF_PATTERNS * HALF_PATTERNS, ZERO);
            self.visit_bytes::<2>(z, runs, |key, weight| joint[key] += weight);
            for (lo, row) in joint.as_chunks::<HALF_PATTERNS>().0.iter().enumerate() {
                for (hi, &weight) in row.iter().enumerate() {
                    if weight != ZERO {
                        add(lo, hi, weight);
                    }
                }
            }
        } else {
            self.visit_pairs::<4>(z, runs, 2, |[a, b, c, d], weight| {
                add(a | b << 4, c | d << 4, weight);
            });
        }
        let mut evals = LaneSums::default();
        for (pattern, bucket) in buckets.iter().enumerate() {
            evals.fmadd::<4>(half(low, pattern), bucket.reduce());
        }
        evals.reduce()
    }

    /// Binds round `bound`'s column coordinate. Each block's pattern width
    /// doubles, entry `low | high << w` becoming `f(low) + rho (f(low) +
    /// f(high))`, and the column weights fold over the bound coordinate.
    /// The last round's bind returns the children instead, in two or four lookups,
    /// since the next tables would be too large (see [`PatternRounds`]).
    pub(super) fn bind(
        &mut self,
        challenge: F128,
        remaining_point: &[F128],
        endpoint: Option<Endpoint>,
    ) -> Result<Option<(MaterializedLayer, [F128; 4])>, ProductTreeError> {
        if self.is_done() {
            return Err(ProductTreeError::Bound);
        }
        let _span = tracing::info_span!("bitz.product_tree_patterns", level = self.level).entered();
        let width = self.pattern_bits(self.bound);
        let last = self.bound + 1 == self.rounds;
        if last || width == 8 {
            self.workspace.split(challenge, width == 16);
            if last {
                return self.materialize(remaining_point, true, endpoint).map(Some);
            }
        } else {
            self.workspace.bind(width, challenge);
        }
        // `eq(r, 0) + eq(r, 1) = 1`, so summing adjacent weights drops the
        // coordinate the next round binds.
        self.column_weights.bind();
        self.bound += 1;
        Ok(None)
    }

    /// The bound children as interleaved child tables over the remaining
    /// variables: one lookup per child, or with `fold` the bind of one more
    /// column coordinate, two or four lookups per child.
    pub(super) fn materialize(
        &mut self,
        point: &[F128],
        fold: bool,
        endpoint: Option<Endpoint>,
    ) -> Result<(MaterializedLayer, [F128; 4]), ProductTreeError> {
        let bound = self.bound + usize::from(fold);
        let column_log = self.leaves.column_log() as usize - bound;
        let weights = if self.active.is_some() && column_log > 0 {
            let mut columns = std::mem::take(&mut self.column_weights);
            columns.bind();
            Some((columns, std::mem::take(&mut self.group_weights)))
        } else {
            None
        };
        let rows = PatternRows {
            pattern: self,
            column_log,
            column_mask: (1 << column_log) - 1,
            table_log: self.pattern_bits(self.bound),
            width: 1 << self.bound,
            fold,
        };
        if let (Some(active), Some(weights)) = (&self.active, weights) {
            let columns = active
                .iter()
                .zip(&self.repeated)
                .map(|(range, &repeated)| (project_columns(range, bound), repeated));
            let (sparse, evals) =
                SparseColumns::from_rows(self.arity, weights, column_log, columns, &rows, endpoint);
            return Ok((MaterializedLayer::Sparse(sparse), evals));
        }
        let (dense, evals) = DenseLayer::from_rows(self.arity, point, endpoint, &rows)?;
        Ok((MaterializedLayer::Dense(dense), evals))
    }
}

/// Low-column-first rows of the dense bank at a packed layer's last reader.
pub(super) struct PatternRows<'a, 'w> {
    pattern: &'a PatternRounds<'w>,
    column_log: usize,
    column_mask: usize,
    table_log: usize,
    width: usize,
    fold: bool,
}

impl PatternRows<'_, '_> {
    #[inline(always)]
    pub(super) fn row_of<const A: usize>(&self, row: usize) -> [F128; A] {
        if self.fold {
            return self.folded_rows::<A, 1>(row)[0];
        }
        let group = row >> self.column_log;
        let column = row & self.column_mask;
        let offset = (group * A) << self.table_log;
        let tables = &self.pattern.workspace.tables[offset..][..A << self.table_log];
        let indices = self
            .pattern
            .patterns_of::<A>(group, column * self.width, self.width);
        std::array::from_fn(|lane| tables[(lane << self.table_log) + indices[lane]])
    }

    #[inline(always)]
    pub(super) fn pair_of<const A: usize>(&self, row: usize) -> [[F128; A]; 2] {
        if self.fold && self.column_log > 0 {
            self.folded_rows(row)
        } else {
            [self.row_of(row), self.row_of(row + 1)]
        }
    }

    /// Two consecutive binds combine four bytes per row. Each pair
    /// occupies one stream word per lane, with no expanded intermediate bank.
    #[inline(always)]
    fn split_rows<const A: usize, const N: usize>(
        &self,
        group: usize,
        column: usize,
    ) -> [[F128; A]; N] {
        let workspace = &self.pattern.workspace;
        let words = workspace.streams.as_ref().map_or([0; A], |streams| {
            streams.padded_group_words::<A>(group, column / 2)
        });
        let lo = workspace.tables.as_chunks::<256>().0;
        let hi = workspace.scratch.as_chunks::<256>().0;
        let half = lo.len() / 2;
        std::array::from_fn(|k| {
            let i = 4 * ((column & 1) + k);
            std::array::from_fn(|h| {
                let b = words[h].to_le_bytes();
                let lane = group * A + h;
                lo[lane][usize::from(b[i])]
                    + hi[lane][usize::from(b[i + 1])]
                    + lo[half + lane][usize::from(b[i + 2])]
                    + hi[half + lane][usize::from(b[i + 3])]
            })
        })
    }

    /// A full pair starts at an even column and fits in one 32-bit window
    /// per lane. An odd sparse boundary needs only one row.
    #[inline(always)]
    fn folded_rows<const A: usize, const N: usize>(&self, row: usize) -> [[F128; A]; N] {
        let group = row >> self.column_log;
        let column = row & self.column_mask;
        if self.table_log == 16 {
            return self.split_rows(group, column);
        }
        let offset = (group * A) << self.table_log;
        let tables = &self.pattern.workspace.tables[offset..][..A << self.table_log];
        let highs = &self.pattern.workspace.scratch[offset..][..A << self.table_log];
        let first = 2 * column * self.width;
        let pairs = self
            .pattern
            .patterns_of::<A>(group, first, 2 * N * self.width);
        let mask = (1 << self.table_log) - 1;
        std::array::from_fn(|k| {
            std::array::from_fn(|lane| {
                let table = lane << self.table_log;
                let bits = pairs[lane] >> (2 * k * self.table_log);
                tables[table + (bits & mask)] + highs[table + ((bits >> self.table_log) & mask)]
            })
        })
    }
}

/// How the bottom layer's rounds 0 and 1 sum their column pairs: by bucket
/// thresholds, or forced to one path for tests and benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "only tests force a path"))]
pub enum PairSums {
    Threshold,
    Direct,
    Buckets,
}

/// A round's path, as [`PatternRounds::sums`] picks it.
#[derive(Clone, Copy)]
enum Sums {
    Direct,
    Buckets,
    HalfBuckets,
}

/// Round 0 sums into buckets once a row group has at least
/// `4^A / 2^BUCKET_THRESHOLD_LOG` column pairs. The value comes from a product
/// count (the contraction costs about two products per bucket, the direct loop
/// at least A per pair) and has not been tuned by measurement.
const BUCKET_THRESHOLD_LOG: u32 = 2;

/// Patterns of one pair of rows in round 1 over leaf children, 4 bits per
/// row. Round 1 buckets once a group has at least this many column pairs:
/// from there the buckets' fixed cost (about ten products per pattern) is at
/// most the direct loop's ten products per pair, and each pair then costs
/// four fused products instead of four plus ten. Not tuned by measurement.
const HALF_PATTERNS: usize = 1 << 8;

struct HalfBucketScratch {
    highs: Vec<[F128; 4]>,
    buckets: Vec<LaneSums>,
    joint: Vec<F128>,
}

impl HalfBucketScratch {
    fn new() -> Self {
        Self {
            highs: vec![[ZERO; 4]; HALF_PATTERNS],
            buckets: vec![LaneSums::default(); HALF_PATTERNS],
            joint: Vec::new(),
        }
    }
}

/// Round zero needs the endpoint, slope, and (for arity four) nodes 2 and 3.
#[derive(Clone, Copy)]
enum Evaluation {
    Endpoint(Endpoint),
    Two,
    Three,
    Leading,
}

/// Sums out the top row of `table`, whose quarter k holds the row's pair
/// pattern `k = low | high << 1`. The row's leaf is 1 or `beta` at each
/// column, so its factor at X is `[1, beta, 1, beta] + X [0, s, s, 0]` with
/// `s = beta + 1`.
fn contract_row(table: &mut [F128], base: F128, point: Evaluation) {
    let quarter = table.len() / 4;
    let (out, rest) = table.split_at_mut(quarter);
    let (ones, rest) = rest.split_at(quarter);
    let (twos, threes) = rest.split_at(quarter);
    let slope = base + ONE;
    let node = match point {
        Evaluation::Two => slope.mul_x(),
        Evaluation::Three => slope.mul_x() + slope,
        Evaluation::Leading | Evaluation::Endpoint(_) => ZERO,
    };
    for (((a, &b), &c), &d) in out.iter_mut().zip(ones).zip(twos).zip(threes) {
        *a = match point {
            Evaluation::Endpoint(Endpoint::Zero) => *a + c + base * (b + d),
            Evaluation::Endpoint(Endpoint::One) => *a + b + base * (c + d),
            Evaluation::Leading => slope * (b + c),
            Evaluation::Two | Evaluation::Three => *a + c + base * (b + d) + node * (b + c),
        };
    }
}

/// Crossed endpoints give the quadratic with one 4 KiB table per pair of lanes.
fn build_pair_lut(t0: &[F128], t1: &[F128], bits: usize) -> [F128; 256] {
    let mut lut = [ZERO; 256];
    for (i, &a) in t0.iter().enumerate() {
        let row = &mut lut[i << bits..][..t1.len()];
        simd::scale(row, t1, a);
    }
    lut
}

#[inline(always)]
fn lut_nodes(
    left: &[F128; 256],
    right: &[F128; 256],
    bits: usize,
    [a, b, c, d]: [usize; 4],
    endpoint: Endpoint,
) -> [[F128; 4]; 2] {
    let pairs = [
        lut_coefficients(left, bits, a, b),
        lut_coefficients(right, bits, c, d),
    ];
    #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
    {
        let [[_, b, c], [_, e, f]] = pairs;
        let scaled = simd::mul_word([b, c, e, f], [2, 4, 2, 4]);
        std::array::from_fn(|i| {
            let [a, b, c] = pairs[i];
            let two = a + scaled[2 * i] + scaled[2 * i + 1];
            let delta = b + c;
            [endpoint.select(a, a + delta), c, two, two + delta]
        })
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "binary-mul-count"))))]
    pairs.map(|p| quadratic_nodes(p, endpoint))
}

#[inline(always)]
fn lut_coefficients(lut: &[F128; 256], bits: usize, a: usize, b: usize) -> [F128; 3] {
    let mask = (1 << bits) - 1;
    let low = (a & mask) << bits;
    let high = a & (mask << bits);
    let p00 = lut[low | (b & mask)];
    let p11 = lut[high | (b >> bits)];
    let middle = lut[low | (b >> bits)] + lut[high | (b & mask)];
    [p00, middle, p00 + middle + p11]
}

/// Bits of a level-`level` block's pattern once `bound` rounds are bound.
const fn pattern_bits(level: u32, bound: usize) -> usize {
    (1 << level) << bound
}
