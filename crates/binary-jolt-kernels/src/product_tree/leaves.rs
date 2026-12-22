use super::{check_arity, layout, mul_four, LayerChildren, ProductTreeError, ONE};
use jolt_field::{Accumulator, F128Accumulator, Field, F128};
use rayon::iter::Either;
use rayon::prelude::*;
use std::alloc::Layout;
use std::ops::Range;

/// Rows a subset-product table covers: `2^TABLE_LOG` rows, so a table has
/// `2^(2^TABLE_LOG) = 256` entries.
pub const TABLE_LOG: u32 = 3;
/// The lowest node level a forest stores; the layers below it read packed bits.
pub const STORED_LEVEL: u32 = TABLE_LOG + 1;

/// `width` bits of a packed table from bit `start`, low bit first. The window
/// stays inside one word when `width` divides 64 and `start` is a multiple of
/// `width`, which every caller's aligned block satisfies.
#[inline]
pub fn window(words: &[u64], start: usize, width: u32) -> usize {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "callers read at most 32 bits"
    )]
    let bits = word_window(words, start, width) as usize;
    bits
}

/// [`window`] for up to 64 bits.
#[inline]
fn word_window(words: &[u64], start: usize, width: u32) -> u64 {
    let word = words.get(start >> 6).copied().unwrap_or_default() >> (start & 63);
    word & (u64::MAX >> (64 - width))
}

/// Number of `2^row_log`-bit columns overlapping `stored_words` 64-bit words, clamped to `columns`.
#[inline]
pub const fn live_columns(stored_words: usize, row_log: u32, columns: usize) -> usize {
    let covered = if let Some(shift) = row_log.checked_sub(6) {
        match 1usize.checked_shl(shift) {
            Some(words_per_column) => stored_words.div_ceil(words_per_column),
            None => (stored_words != 0) as usize,
        }
    } else if stored_words > usize::MAX >> (6 - row_log) {
        usize::MAX
    } else {
        stored_words << (6 - row_log)
    };
    if covered < columns {
        covered
    } else {
        columns
    }
}

/// A packed bit table read as forest leaves: `x_ij` is bit `i + R j`, and
/// leaf `(i, j)` is `1 + (beta_i + 1) x_ij` for the row base `beta_i`.
#[derive(Clone, Copy, Debug)]
pub struct BitLeaves<'a> {
    words: &'a [u64],
    bases: &'a [F128],
    row_log: u32,
    column_log: u32,
}

impl<'a> BitLeaves<'a> {
    pub fn new(
        words: &'a [u64],
        bases: &'a [F128],
        row_log: u32,
        column_log: u32,
    ) -> Result<Self, ProductTreeError> {
        let Some(expected) = row_log
            .checked_add(column_log)
            .and_then(|variables| 1usize.checked_shl(variables))
            .map(|bits| bits.div_ceil(64))
        else {
            return Err(ProductTreeError::Words {
                expected: usize::MAX,
                got: words.len(),
            });
        };
        if words.len() > expected {
            return Err(ProductTreeError::Words {
                expected,
                got: words.len(),
            });
        }
        if bases.len() != 1 << row_log {
            return Err(ProductTreeError::Bases {
                expected: 1 << row_log,
                got: bases.len(),
            });
        }
        Ok(Self {
            words,
            bases,
            row_log,
            column_log,
        })
    }

    pub const fn column_log(&self) -> u32 {
        self.column_log
    }

    pub(super) const fn row_log(&self) -> u32 {
        self.row_log
    }

    pub(super) const fn rows(&self) -> usize {
        1 << self.row_log
    }

    pub(super) const fn columns(&self) -> usize {
        1 << self.column_log
    }

    pub(super) const fn live_columns(&self) -> usize {
        live_columns(self.words.len(), self.row_log, self.columns())
    }

    pub(super) fn bases(&self) -> &'a [F128] {
        self.bases
    }

    /// The bits of rows `[2^log z, 2^log (z + 1))` in column j, row
    /// `2^log z + i` at bit i.
    #[inline]
    pub(super) fn block(&self, log: u32, z: usize, j: usize) -> usize {
        window(self.words, (z << log) + (j << self.row_log), 1 << log)
    }

    /// The bits regrouped by block of `2^log` rows: each block's bits run
    /// across the columns, so its bits in consecutive columns are one window.
    /// A task transposes [`LINE_TILES`] source words of every column in one
    /// column band, so it reads whole cache lines and writes whole rows of
    /// the band.
    pub(super) fn block_streams(&self, log: u32) -> BlockStreams {
        let _span = tracing::info_span!("bitz.product_tree_pack", level = log).entered();
        let bits = 1usize << log;
        let per_word = 64 / bits;
        let columns = self.columns();
        let live_columns = self.live_columns();
        let column_tiles = (columns * bits).div_ceil(64);
        let live_column_tiles = live_columns.div_ceil(per_word);
        let band_tiles = column_tiles.min(1 << BAND_TILES_LOG);
        let live_bands = live_column_tiles.div_ceil(band_tiles);
        let blocks = self.rows() >> log;
        let source_bits = self.row_log.min(6);
        let source_tiles = blocks.div_ceil(per_word);
        let line_tiles = source_tiles.min(LINE_TILES);
        let task_blocks = blocks.min(line_tiles * per_word);
        let tile_blocks = task_blocks.min(per_word);
        let lines = blocks / task_blocks;
        let mut words = vec![0; live_bands * blocks * band_tiles];
        let mut nonzero_words = vec![0u64; live_bands * blocks];
        words
            .par_chunks_mut(task_blocks * band_tiles)
            .zip(nonzero_words.par_chunks_mut(task_blocks))
            .enumerate()
            .for_each(|(task, (words, nz))| {
                let (band, line) = (task / lines, task % lines);
                let mut squares = [[0u64; 64]; LINE_TILES];
                let band_limit =
                    band_tiles.min(live_column_tiles.saturating_sub(band * band_tiles));
                for tile in 0..band_limit {
                    let column_tile = band * band_tiles + tile;
                    for k in 0..per_word {
                        let column = column_tile * per_word + k;
                        for (s, square) in squares.iter_mut().take(line_tiles).enumerate() {
                            square[k] = if column < live_columns {
                                let start =
                                    ((line * line_tiles + s) << 6) + (column << self.row_log);
                                word_window(self.words, start, 1 << source_bits)
                            } else {
                                0
                            };
                        }
                    }
                    for (s, square) in squares.iter_mut().take(line_tiles).enumerate() {
                        let union = square[..per_word]
                            .iter()
                            .fold(0, |union, &word| union | word);
                        if union == 0 {
                            continue;
                        }
                        transpose(square, bits);
                        for (block, &word) in square.iter().take(tile_blocks).enumerate() {
                            let local_block = s * per_word + block;
                            words[local_block * band_tiles + tile] = word;
                            if word != 0 {
                                nz[local_block] |= 1u64 << tile;
                            }
                        }
                    }
                }
            });
        BlockStreams {
            words,
            blocks,
            columns,
            bands: live_bands,
            band_log: band_tiles.trailing_zeros(),
            bits,
            nonzero_words,
        }
    }

    /// Fills `table` with `prod_{i in m} beta_{2^log z + i}` for every subset
    /// m of block z's rows, `log <= TABLE_LOG`.
    pub(super) fn subset_products(&self, log: u32, z: usize, table: &mut [F128]) {
        let rows = 1 << log;
        table[0] = ONE;
        for (i, &base) in self.bases.iter().skip(z * rows).take(rows).enumerate() {
            let bit = 1 << i;
            #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
            if bit >= 4 {
                let (low, high) = table.split_at_mut(bit);
                crate::simd::scale(&mut high[..bit], low, base);
                continue;
            }
            table[bit] = base;
            for subset in 1..bit {
                table[bit | subset] = table[subset] * base;
            }
        }
    }
}

/// Source words per column that one [`BitLeaves::block_streams`] task reads:
/// one cache line.
const LINE_TILES: usize = 8;
/// Output words per block in one column band of [`BlockStreams`].
const BAND_TILES_LOG: u32 = 6;

/// Each block's bits across the columns, as [`BitLeaves::block_streams`]
/// lays them out: block z's bits in column j start at bit `bits j` of its
/// stream, whose word w sits in band `w / 2^band_log`, band-major, then
/// block-major.
pub(super) struct BlockStreams {
    words: Vec<u64>,
    blocks: usize,
    columns: usize,
    bands: usize,
    band_log: u32,
    bits: usize,
    /// Bit `tile` of `nonzero_words[band * blocks + z]` is set iff word
    /// `band * 2^band_log + tile` of block `z`'s stream is nonzero.
    nonzero_words: Vec<u64>,
}

impl BlockStreams {
    #[cfg(test)]
    pub(super) fn nonzero_columns(&self, block: usize, arity: usize) -> Range<usize> {
        if self.group_nonzero_columns(block, arity).is_empty() {
            return 0..0;
        }
        let per_word = 64 / self.bits;
        let tile_start = (block * self.bits / 64) * per_word;
        let tile_len = (tile_start + per_word).min(self.blocks) - tile_start;
        self.group_nonzero_columns(tile_start, tile_len)
    }

    #[inline(always)]
    fn group_band_mask(&self, block: usize, arity: usize, band: usize) -> u64 {
        let base = band * self.blocks + block;
        self.nonzero_words[base..base + arity]
            .iter()
            .fold(0, |acc, &word| acc | word)
    }

    /// Tight column bounding box covering every nonzero word of blocks
    /// `block..block + arity`.
    pub(super) fn group_nonzero_columns(&self, block: usize, arity: usize) -> Range<usize> {
        let band_tiles = 1usize << self.band_log;
        let per_word = 64 / self.bits;
        let mut first_word = None;
        let mut last_word = 0usize;
        for band in 0..self.bands {
            let mask = self.group_band_mask(block, arity, band);
            if mask != 0 {
                let base = band * band_tiles;
                if first_word.is_none() {
                    first_word = Some(base + mask.trailing_zeros() as usize);
                }
                last_word = base + (63 - mask.leading_zeros() as usize);
            }
        }
        match first_word {
            Some(first) => first * per_word..((last_word + 1) * per_word).min(self.columns),
            None => 0..0,
        }
    }

    /// The high column bit is redundant only if every lane agrees across
    /// both halves. Require complete bands so partial storage stays on the
    /// ordinary zero-padded path.
    pub(super) fn repeats_half(&self, block: usize, arity: usize) -> bool {
        let band_columns = (64 / self.bits) << self.band_log;
        if self.bands < 2 || self.bands * band_columns != self.columns {
            return false;
        }
        let half = self.bands / 2;
        let band_words = self.blocks << self.band_log;
        let width = arity << self.band_log;
        let (low, high) = self.words.split_at(half * band_words);
        (0..half).all(|band| {
            let start = band * band_words + (block << self.band_log);
            low[start..start + width] == high[start..start + width]
        })
    }

    /// Visits maximal contiguous column-pair ranges whose backing words are
    /// nonzero in at least one block of `block..block + arity`, bypassing
    /// interior zero holes.
    pub(super) fn for_each_nonzero_pair_run(
        &self,
        block: usize,
        arity: usize,
        total_pairs: usize,
        pairs_per_word: usize,
        mut f: impl FnMut(Range<usize>),
    ) {
        let band_tiles = 1usize << self.band_log;
        let mut emit = |start: usize, end: usize| {
            let p_start = start * pairs_per_word;
            let p_end = (end * pairs_per_word).min(total_pairs);
            if p_start < p_end {
                f(p_start..p_end);
            }
        };
        let mut run_start: Option<usize> = None;
        let mut run_end = 0usize;
        for band in 0..self.bands {
            let mut mask = self.group_band_mask(block, arity, band);
            if mask == 0 {
                if let Some(start) = run_start.take() {
                    emit(start, run_end);
                }
                continue;
            }
            let base = band * band_tiles;
            if mask == u64::MAX {
                match run_start {
                    Some(_) if run_end == base => run_end = base + band_tiles,
                    Some(start) => {
                        emit(start, run_end);
                        run_start = Some(base);
                        run_end = base + band_tiles;
                    }
                    None => {
                        run_start = Some(base);
                        run_end = base + band_tiles;
                    }
                }
                continue;
            }
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                let ones = (mask >> tz).trailing_ones() as usize;
                let word_start = base + tz;
                let word_end = word_start + ones;
                match run_start {
                    Some(_) if run_end == word_start => run_end = word_end,
                    Some(start) => {
                        emit(start, run_end);
                        run_start = Some(word_start);
                        run_end = word_end;
                    }
                    None => {
                        run_start = Some(word_start);
                        run_end = word_end;
                    }
                }
                if tz + ones >= 64 {
                    mask = 0;
                } else {
                    mask &= !(((1u64 << ones) - 1) << tz);
                }
            }
        }
        if let Some(start) = run_start {
            emit(start, run_end);
        }
    }

    /// Runs start on word boundaries and omit bands outside the live prefix.
    #[inline(always)]
    pub(super) fn group_words<const A: usize>(&self, group: usize, word: usize) -> [u64; A] {
        let band = word >> self.band_log;
        let first = ((band * self.blocks + group * A) << self.band_log)
            + (word & ((1 << self.band_log) - 1));
        std::array::from_fn(|h| self.words[first + (h << self.band_log)])
    }

    /// Dense materialization also visits bands beyond the stored prefix.
    #[inline(always)]
    pub(super) fn padded_group_words<const A: usize>(&self, group: usize, word: usize) -> [u64; A] {
        if word >> self.band_log >= self.bands {
            [0; A]
        } else {
            self.group_words(group, word)
        }
    }

    /// Block z's bits in `count` columns from `first`, column `first + k` at
    /// bit `bits k`: at most 32 bits, with `first` a multiple of `count`.
    #[inline]
    pub(super) fn pattern(&self, z: usize, first: usize, count: usize) -> usize {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a pattern has at most 32 bits"
        )]
        let width = (count * self.bits) as u32;
        let bit = first * self.bits;
        let word = bit >> 6;
        let band_mask = (1 << self.band_log) - 1;
        let index =
            (((word >> self.band_log) * self.blocks + z) << self.band_log) | (word & band_mask);
        window(&self.words, (index << 6) | (bit & 63), width)
    }
}

/// Transposes the leading `64 / bits` words of `square` as a square matrix
/// of `bits`-bit elements, element e of word k at bits `[bits e, bits
/// (e + 1))`: each step swaps the off-diagonal halves of every block.
fn transpose(square: &mut [u64; 64], bits: usize) {
    // Constant shifts let the compiler vectorize the independent butterflies.
    #[inline(always)]
    fn step<const N: usize>(words: &mut [u64], bits: usize) {
        let shift = (N / 2) * bits;
        let mask = u64::MAX / ((1 << shift) + 1);
        for block in words.as_chunks_mut::<N>().0 {
            let (left, right) = block.split_at_mut(N / 2);
            for (a, b) in left.iter_mut().zip(right) {
                let swap = ((*a >> shift) ^ *b) & mask;
                *b ^= swap;
                *a ^= swap << shift;
            }
        }
    }
    fn transpose_words<const BITS: usize>(square: &mut [u64; 64]) {
        let words = &mut square[..64 / BITS];
        if BITS == 1 {
            step::<64>(words, BITS);
        }
        if BITS <= 2 {
            step::<32>(words, BITS);
        }
        if BITS <= 4 {
            step::<16>(words, BITS);
        }
        step::<8>(words, BITS);
        step::<4>(words, BITS);
        step::<2>(words, BITS);
    }
    match bits {
        1 => transpose_words::<1>(square),
        2 => transpose_words::<2>(square),
        4 => transpose_words::<4>(square),
        _ => transpose_words::<8>(square),
    }
}

/// A forest's roots and the node levels it stores. Levels from
/// `STORED_LEVEL` up are products; the base one multiplies `256`-entry
/// subset-product lookups. Layers whose children sit lower read the packed
/// bits instead, so no node below `STORED_LEVEL` is ever stored.
pub struct ProductForest<'a> {
    leaves: BitLeaves<'a>,
    /// The child levels of the layers that read packed bits, from the leaves
    /// up.
    packed: Vec<u32>,
    /// Interleaved child tables of the layers whose children are stored,
    /// from the leaves up.
    stored: Vec<Vec<F128>>,
    roots: Vec<F128>,
}

impl<'a> ProductForest<'a> {
    /// `arity_logs` lists the layers from the leaves up and must cover the
    /// row variables. Collects the root of each tree for callers that need them.
    pub fn new(leaves: BitLeaves<'a>, arity_logs: &[u32]) -> Result<Self, ProductTreeError> {
        let _ =
            Layout::array::<F128>(leaves.columns()).map_err(|_| ProductTreeError::TableShape {
                vars: leaves.column_log as usize,
            })?;
        let mut forest = Self::prepare(leaves, arity_logs, false)?.0;
        forest.roots = forest.root_values().collect();
        Ok(forest)
    }

    /// Prepares the scheduled children and returns the initial scalar claim,
    /// the roots weighted by `weights`, one weight per column.
    pub fn with_root(
        leaves: BitLeaves<'a>,
        arity_logs: &[u32],
        weights: &[F128],
    ) -> Result<(Self, F128), ProductTreeError> {
        if weights.len() != leaves.columns() {
            return Err(ProductTreeError::TableShape {
                vars: leaves.column_log as usize,
            });
        }
        let forest = Self::prepare(leaves, arity_logs, false)?.0;
        let root = weighted_roots(forest.root_values(), weights);
        Ok((forest, root))
    }

    pub(super) fn prepare(
        leaves: BitLeaves<'a>,
        arity_logs: &[u32],
        compact: bool,
    ) -> Result<(Self, Option<WordBank>), ProductTreeError> {
        let mut bank = None;
        for &arity_log in arity_logs {
            let _ = check_arity(arity_log)?;
        }
        if arity_logs.is_empty() || arity_logs.iter().sum::<u32>() != leaves.row_log {
            return Err(ProductTreeError::Layers {
                row_log: leaves.row_log,
            });
        }
        let mut levels = arity_logs
            .iter()
            .scan(0, |level, &arity_log| {
                let child = *level;
                *level += arity_log;
                Some(child)
            })
            .collect::<Vec<_>>();
        let first_stored = levels.partition_point(|&level| level < STORED_LEVEL);
        let upper = &arity_logs[first_stored..];
        let mut stored = Vec::with_capacity(upper.len());
        if let (Some(&base), Some((&first, rest))) = (levels.get(first_stored), upper.split_first())
        {
            let _ = leaves
                .columns()
                .checked_shl(leaves.row_log - base)
                .and_then(|count| Layout::array::<F128>(count).ok())
                .ok_or(ProductTreeError::TableShape {
                    vars: leaves.column_log as usize,
                })?;
            let mut arity = 1 << first;
            let (mut nodes, rest) = match (base, first, rest) {
                (STORED_LEVEL, 2, [2, rest @ ..]) => {
                    let tables = subset_tables(&leaves, TABLE_LOG);
                    if compact && leaves.column_log >= BUILD_TILE_LOG {
                        let mut words = vec![0; leaves.columns() * (leaves.rows() / 64)];
                        let parents = word_levels(&leaves, &tables, &mut words, |word, _| word);
                        let groups = words
                            .par_chunks_exact(leaves.columns())
                            .map(|group| {
                                let (lo, hi) = group.split_at(group.len() / 2);
                                let repeated = lo == hi;
                                let distinct = if repeated { lo } else { group };
                                let columns = distinct
                                    .iter()
                                    .rposition(|&word| word != 0)
                                    .map_or(0, |last| last + 1);
                                WordGroup { repeated, columns }
                            })
                            .collect();
                        bank = Some(WordBank {
                            groups,
                            words,
                            tables,
                            column_log: leaves.column_log,
                        });
                        (parents, rest)
                    } else {
                        let mut children =
                            F128::zeroed_vec(leaves.columns() * (leaves.rows() / 16));
                        let parents = word_levels(
                            &leaves,
                            &tables,
                            children.as_chunks_mut::<4>().0,
                            |_, values| values,
                        );
                        stored.push(children);
                        (parents, rest)
                    }
                }
                _ => (base_nodes(&leaves, base, arity), rest),
            };
            for &next in rest {
                let next_arity = 1 << next;
                let parents = parent_nodes(
                    &nodes,
                    leaves.columns(),
                    leaves.live_columns(),
                    arity,
                    next_arity,
                );
                stored.push(std::mem::replace(&mut nodes, parents));
                arity = next_arity;
            }
            stored.push(nodes);
        }
        levels.truncate(first_stored);
        Ok((
            Self {
                leaves,
                packed: levels,
                stored,
                roots: Vec::new(),
            },
            bank,
        ))
    }

    pub(super) fn root_values(&self) -> impl IndexedParallelIterator<Item = F128> + '_ {
        let leaves = &self.leaves;
        let columns = leaves.columns();
        let live_columns = leaves.live_columns();
        if let Some(top) = self.stored.last() {
            return Either::Left(top.par_chunks_exact(top.len() / columns).enumerate().map(
                move |(column, children)| {
                    if column < live_columns {
                        node_product(children)
                    } else {
                        ONE
                    }
                },
            ));
        }
        let block_log = leaves.row_log.min(TABLE_LOG);
        let entries = 1 << (1 << block_log);
        let tables = subset_tables(leaves, block_log);
        Either::Right((0..columns).into_par_iter().map(move |column| {
            if column < live_columns {
                base_node(leaves, block_log, 0, column, entries, &tables)
            } else {
                ONE
            }
        }))
    }

    /// Column-ordered roots collected by [`Self::new`].
    /// [`Self::with_root`] prepares a scalar claim and leaves this slice empty.
    pub fn roots(&self) -> &[F128] {
        &self.roots
    }

    /// Every layer's children, top layer first, for
    /// [`super::LayerProver::new`].
    pub fn into_layers(self) -> Vec<LayerChildren<'a>> {
        let leaves = self.leaves;
        let mut layers = self
            .packed
            .into_iter()
            .map(|level| LayerChildren::Packed { leaves, level })
            .chain(self.stored.into_iter().map(LayerChildren::Stored))
            .collect::<Vec<_>>();
        layers.reverse();
        layers
    }
}

/// Columns per task of the stored-level builders: a task writes one parent's
/// nodes over this many columns, so even the levels near the root, with few
/// parents, split across the pool.
const BUILD_TILE_LOG: u32 = 10;

/// A word contains four 16-row children. A one-byte word has only one
/// nontrivial lookup, which is also the parent.
#[inline(always)]
fn word_children(word: u64, tables: &[[F128; 256]]) -> [F128; 4] {
    let bytes = word.to_le_bytes();
    if word <= u64::from(u8::MAX) {
        return [tables[0][usize::from(bytes[0])], ONE, ONE, ONE];
    }
    let lanes = |offset: usize| {
        std::array::from_fn(|h| {
            let i = 2 * h + offset;
            tables[i][usize::from(bytes[i])]
        })
    };
    mul_four(lanes(0), lanes(1))
}

pub(super) fn weighted_roots(
    roots: impl IndexedParallelIterator<Item = F128>,
    weights: &[F128],
) -> F128 {
    roots
        .zip(weights)
        .with_min_len(256)
        .fold(F128Accumulator::default, |mut acc, (value, &weight)| {
            acc.fmadd(value, weight);
            acc
        })
        .reduce(F128Accumulator::default, |mut a, b| {
            a.merge(b);
            a
        })
        .reduce()
}

/// One source word per group of four level-four children, in column
/// binding order. The upper levels need only their product. Expanding
/// after the first challenge halves the largest field allocation.
pub(super) struct WordBank {
    pub(super) words: Vec<u64>,
    tables: Vec<F128>,
    pub(super) column_log: u32,
    pub(super) groups: Vec<WordGroup>,
}

pub(super) struct WordGroup {
    pub(super) repeated: bool,
    /// End of the nonzero prefix, excluding any repeated half.
    pub(super) columns: usize,
}

impl WordBank {
    #[inline(always)]
    pub(super) fn children(&self, row: usize) -> [F128; 4] {
        let first = (row >> self.column_log) * 8;
        word_children(
            self.words[row],
            &self.tables.as_chunks::<256>().0[first..][..8],
        )
    }
}

/// Write the first two quaternary levels together. The four child streams
/// of a parent group are disjoint, and their input words are adjacent.
fn word_levels<T: Send>(
    leaves: &BitLeaves<'_>,
    tables: &[F128],
    children: &mut [T],
    store: impl Fn(u64, [F128; 4]) -> T + Sync,
) -> Vec<F128> {
    let columns = leaves.columns();
    let stride = leaves.rows() / 64;
    let mut parents = F128::zeroed_vec(columns * stride);
    children
        .par_chunks_exact_mut(4 * columns)
        .zip(parents.as_chunks_mut::<4>().0.par_chunks_exact_mut(columns))
        .enumerate()
        .for_each(|(group, (rows, out))| {
            let tables = &tables.as_chunks::<256>().0[group * 32..][..32];
            let (a, rest) = rows.split_at_mut(columns);
            let (b, rest) = rest.split_at_mut(columns);
            let (c, d) = rest.split_at_mut(columns);
            (a, b, c, d, out)
                .into_par_iter()
                .with_min_len(1 << BUILD_TILE_LOG)
                .enumerate()
                .for_each(|(column, (a, b, c, d, out))| {
                    let first = column * stride + 4 * group;
                    for (h, dst) in [a, b, c, d].into_iter().enumerate() {
                        let word = leaves.words.get(first + h).copied().unwrap_or_default();
                        let values = word_children(word, &tables[8 * h..][..8]);
                        *dst = store(word, values);
                        out[h] = if word <= u64::from(u8::MAX) {
                            values[0]
                        } else {
                            (values[0] * values[1]) * (values[2] * values[3])
                        };
                    }
                });
        });
    parents
}

/// The nodes of level `base`, laid out as the children of a layer of arity
/// A (entry `(j + C p, h)` at `A (j + C p) + h` holds node
/// `(A p + h, j)`). Each node multiplies the subset-product lookups of its
/// `2^TABLE_LOG`-row blocks, or reads one lookup when `base` is lower.
fn base_nodes(leaves: &BitLeaves<'_>, base: u32, arity: usize) -> Vec<F128> {
    let block_log = base.min(TABLE_LOG);
    let blocks = 1usize << (base - block_log);
    let entries = 1usize << (1 << block_log);
    let tables = subset_tables(leaves, block_log);
    let columns = leaves.columns();
    let live_columns = leaves.live_columns();
    let tile = columns.min(1 << BUILD_TILE_LOG);
    // Every entry is written below, by the task that owns it.
    let mut nodes = F128::zeroed_vec(columns << (leaves.row_log - base));
    nodes
        .par_chunks_mut(tile * arity)
        .enumerate()
        .for_each(|(task, nodes)| {
            let parent = task / (columns / tile);
            let first_column = task % (columns / tile) * tile;
            let live = live_columns.saturating_sub(first_column).min(tile);
            let (active, tail) = nodes.split_at_mut(live * arity);
            tail.fill(ONE);
            // A quaternary level-four group occupies exactly one source
            // word. The eight byte tables for it fit together in L1.
            if base == STORED_LEVEL && arity == 4 {
                let stride = leaves.rows() / 64;
                let lookups = &tables.as_chunks::<256>().0[parent * 8..][..8];
                for (k, out) in active.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let word = leaves
                        .words
                        .get((first_column + k) * stride + parent)
                        .copied()
                        .unwrap_or_default();
                    *out = word_children(word, lookups);
                }
                return;
            }
            for (k, nodes) in active.chunks_exact_mut(arity).enumerate() {
                for (h, node) in nodes.iter_mut().enumerate() {
                    let first = (parent * arity + h) * blocks;
                    let tables = &tables[first * entries..][..blocks * entries];
                    *node = base_node(leaves, block_log, first, first_column + k, entries, tables);
                }
            }
        });
    nodes
}

/// The subset-product table of every `2^block_log`-row block, block z's
/// `2^(2^block_log)` entries from `z 2^(2^block_log)`.
fn subset_tables(leaves: &BitLeaves<'_>, block_log: u32) -> Vec<F128> {
    let entries = 1usize << (1 << block_log);
    let mut tables = F128::zeroed_vec((leaves.rows() >> block_log) * entries);
    tables
        .par_chunks_exact_mut(entries)
        .enumerate()
        .for_each(|(block, table)| leaves.subset_products(block_log, block, table));
    tables
}

#[inline]
fn base_node(
    leaves: &BitLeaves<'_>,
    block_log: u32,
    first: usize,
    column: usize,
    entries: usize,
    tables: &[F128],
) -> F128 {
    tables
        .chunks_exact(entries)
        .enumerate()
        .map(|(block, table)| table[leaves.block(block_log, first + block, column)])
        .reduce(|product, lookup| product * lookup)
        .unwrap_or(ONE)
}

#[inline]
fn node_product(children: &[F128]) -> F128 {
    children
        .iter()
        .copied()
        .reduce(|product, child| product * child)
        .unwrap_or(ONE)
}

/// The parents of `children`, interleaved for a layer of arity `A`, laid
/// out as the children of the next layer, of arity `next`.
fn parent_nodes(
    children: &[F128],
    columns: usize,
    live_columns: usize,
    arity: usize,
    next: usize,
) -> Vec<F128> {
    let tile = columns.min(1 << BUILD_TILE_LOG);
    // Every entry is written below, by the task that owns it.
    let mut parents = F128::zeroed_vec(children.len() / arity);
    parents
        .par_chunks_mut(tile * next)
        .enumerate()
        .for_each(|(task, parents)| {
            let group = task / (columns / tile);
            let first_column = task % (columns / tile) * tile;
            let live = live_columns.saturating_sub(first_column).min(tile);
            let (active, tail) = parents.split_at_mut(live * next);
            tail.fill(ONE);
            let offset = first_column * next;
            let children = &children[group * columns * next * arity..][..columns * next * arity];
            for h in 0..next {
                let start = layout::parent_child(
                    [offset + h, columns, arity, next],
                    |left, right| left + right,
                    |left, right| left * right,
                    |left, right| left / right,
                    |left, right| left % right,
                );
                for (out, nodes) in active
                    .chunks_exact_mut(next)
                    .zip(children[start..].chunks_exact(arity))
                {
                    out[h] = node_product(nodes);
                }
            }
        });
    parents
}
