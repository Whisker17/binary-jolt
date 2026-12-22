use super::map::{Groups, Plan};
use super::{ColumnMap, ReductionError};
use crate::par::CycleChunks;
use crate::source::{CycleSource, ValidatedTrace};
use binary_jolt_arith::fill_interleaved_subset_sums;
use jolt_field::F128;
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;

const ZERO: F128 = F128::from_raw(0);

pub(super) enum Encoding {
    Bits,
    Indicators,
}

pub(super) fn fill_table<const K: usize>(
    arena: &mut Vec<[F128; K]>,
    weights: &[Vec<F128>],
    destinations: &[usize; K],
    start: usize,
    bits: usize,
    encoding: Encoding,
) {
    let offset = arena.len();
    arena.resize(offset + (1 << bits), [ZERO; K]);
    let table = &mut arena[offset..];
    match encoding {
        Encoding::Bits => fill_interleaved_subset_sums(
            table,
            (start..start + bits)
                .map(|column| std::array::from_fn(|slot| weights[destinations[slot]][column])),
        ),
        Encoding::Indicators => {
            // A digit selects a one-hot column, not the bits of its index.
            for (index, entry) in table.iter_mut().enumerate().skip(1) {
                *entry = std::array::from_fn(|slot| weights[destinations[slot]][start + index - 1]);
            }
        }
    }
}

#[inline(always)]
fn xor4<const K: usize>(a: [F128; K], b: [F128; K], c: [F128; K], d: [F128; K]) -> [F128; K] {
    use crate::simd::xor;
    xor(xor(a, b), xor(c, d))
}

struct WordView<'a, const K: usize> {
    word: usize,
    tables: &'a [[[F128; K]; 256]; 8],
}
struct DigitView<'a, const K: usize> {
    column: usize,
    table: &'a [[F128; K]],
}
struct FlagView<'a, const K: usize> {
    columns: [usize; 8],
    count: usize,
    table: &'a [[F128; K]],
}
struct Views<R, const K: usize> {
    destinations: [usize; K],
    ranges: Vec<R>,
}
struct GroupViews<'a, const K: usize> {
    words: Vec<Views<WordView<'a, K>, K>>,
    indicators: Vec<Views<DigitView<'a, K>, K>>,
    flags: Vec<Views<FlagView<'a, K>, K>>,
}
impl<const K: usize> Groups<K> {
    #[expect(
        clippy::expect_used,
        reason = "compiled arena offsets and byte-table dimensions are fixed"
    )]
    fn views(&self) -> GroupViews<'_, K> {
        GroupViews {
            words: self
                .words
                .iter()
                .map(|group| Views {
                    destinations: group.destinations,
                    ranges: group
                        .ranges
                        .iter()
                        .map(|range| WordView {
                            word: range.word,
                            tables: group.arena[range.offset..range.offset + 2048]
                                .as_chunks::<256>()
                                .0
                                .try_into()
                                .expect("eight complete byte tables"),
                        })
                        .collect(),
                })
                .collect(),
            indicators: self
                .indicators
                .iter()
                .map(|group| Views {
                    destinations: group.destinations,
                    ranges: group
                        .ranges
                        .iter()
                        .map(|range| DigitView {
                            column: range.column,
                            table: &group.arena[range.offset..=range.offset + range.mask],
                        })
                        .collect(),
                })
                .collect(),
            flags: self
                .flags
                .iter()
                .map(|group| Views {
                    destinations: group.destinations,
                    ranges: group
                        .ranges
                        .iter()
                        .map(|range| FlagView {
                            columns: range.columns,
                            count: range.count,
                            table: &group.arena[range.offset..=range.offset + range.mask],
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

impl<const K: usize> GroupViews<'_, K> {
    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "compiled destinations are distinct and within N"
    )]
    fn destinations<'a, const N: usize>(
        output: &'a mut [[F128; 256]; N],
        destinations: &[usize; K],
    ) -> [&'a mut [F128; 256]; K] {
        output
            .get_disjoint_mut(*destinations)
            .expect("distinct output columns")
    }
    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "the table dispatcher selects its exact fixed width"
    )]
    fn fixed_indicators<const W: usize>(
        table: &[[F128; K]],
        output: &mut [&mut [F128; 256]; K],
        digits: &[u16],
        columns: usize,
        column: usize,
        len: usize,
    ) {
        let table: &[[F128; K]; W] = table.try_into().expect("fixed table width");
        let n = len.min(256);
        if column >= columns || digits.len() < n * columns {
            return;
        }
        for cycle in 0..n {
            let digit = digits[cycle * columns + column];
            let values = table[usize::from(digit.saturating_sub(1)) & (W - 1)];
            for (destination, value) in output.iter_mut().zip(values) {
                destination[cycle] += value;
            }
        }
    }
    fn indexed_indicators(
        table: &[[F128; K]],
        output: &mut [&mut [F128; 256]; K],
        digits: &[u16],
        columns: usize,
        column: usize,
        len: usize,
    ) {
        macro_rules! widths {
            ($($width:literal),*) => {
                match table.len() {
                    $($width => Self::fixed_indicators::<$width>(table, output, digits, columns, column, len),)*
                    _ => {},
                }
            };
        }
        widths!(1, 2, 4, 8, 16, 32, 64, 128, 256);
    }
    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "the table dispatcher selects its exact fixed width"
    )]
    fn fixed_flags<const W: usize>(
        table: &[[F128; K]],
        output: &mut [&mut [F128; 256]; K],
        digits: &[u16],
        columns: usize,
        flag_columns: &[usize],
        len: usize,
    ) {
        let table: &[[F128; K]; W] = table.try_into().expect("fixed table width");
        let n = len.min(256);
        if digits.len() < n * columns {
            return;
        }
        let all_in_bounds = flag_columns.iter().all(|&c| c < columns);
        if all_in_bounds {
            for cycle in 0..n {
                let row = cycle * columns;
                let mut mask = 0;
                for (bit, &column) in flag_columns.iter().enumerate() {
                    mask |= usize::from(digits[row + column] != 0) << bit;
                }
                let values = table[mask & (W - 1)];
                for (destination, value) in output.iter_mut().zip(values) {
                    destination[cycle] += value;
                }
            }
        } else {
            for cycle in 0..n {
                let row = cycle * columns;
                let mut mask = 0;
                for (bit, &column) in flag_columns.iter().enumerate() {
                    let present = column < columns && digits[row + column] != 0;
                    mask |= usize::from(present) << bit;
                }
                let values = table[mask & (W - 1)];
                for (destination, value) in output.iter_mut().zip(values) {
                    destination[cycle] += value;
                }
            }
        }
    }
    fn indexed_flags(
        table: &[[F128; K]],
        output: &mut [&mut [F128; 256]; K],
        digits: &[u16],
        columns: usize,
        flag_columns: &[usize],
        len: usize,
    ) {
        macro_rules! widths {
            ($($width:literal),*) => {
                match table.len() {
                    $($width => Self::fixed_flags::<$width>(table, output, digits, columns, flag_columns, len),)*
                    _ => {},
                }
            };
        }
        widths!(1, 2, 4, 8, 16, 32, 64, 128, 256);
    }
    fn digit_columns(&self) -> usize {
        self.indicators
            .iter()
            .flat_map(|group| group.ranges.iter().map(|range| range.column))
            .chain(self.flags.iter().flat_map(|group| {
                group
                    .ranges
                    .iter()
                    .flat_map(|range| range.columns[..range.count].iter().copied())
            }))
            .max()
            .map_or(0, |column| column + 1)
    }
    fn accumulate<const N: usize, S: CycleSource>(
        &self,
        source: &S,
        digits: &[u16],
        columns: usize,
        start: usize,
        len: usize,
        output: &mut [[F128; 256]; N],
    ) {
        let n = len.min(256);
        let mut word_buf = [0_u64; 256];
        for group in &self.words {
            let mut destinations = Self::destinations(output, &group.destinations);
            for range in &group.ranges {
                source.trace_word_block(range.word, start, &mut word_buf[..n]);
                let tables = range.tables;
                for (cycle, &word) in word_buf[..n].iter().enumerate() {
                    if word == 0 {
                        continue;
                    }
                    let lo = word as u32;
                    let b0 = tables[0][(lo & 0xff) as usize];
                    let b1 = tables[1][((lo >> 8) & 0xff) as usize];
                    let b2 = tables[2][((lo >> 16) & 0xff) as usize];
                    let b3 = tables[3][(lo >> 24) as usize];
                    let mut value = xor4(b0, b1, b2, b3);
                    let hi = (word >> 32) as u32;
                    if hi != 0 {
                        let b4 = tables[4][(hi & 0xff) as usize];
                        let b5 = tables[5][((hi >> 8) & 0xff) as usize];
                        let b6 = tables[6][((hi >> 16) & 0xff) as usize];
                        let b7 = tables[7][(hi >> 24) as usize];
                        value = crate::simd::xor(value, xor4(b4, b5, b6, b7));
                    }
                    for (destination, value) in destinations.iter_mut().zip(value) {
                        destination[cycle] += value;
                    }
                }
            }
        }
        for group in &self.indicators {
            let mut destinations = Self::destinations(output, &group.destinations);
            for range in &group.ranges {
                Self::indexed_indicators(
                    range.table,
                    &mut destinations,
                    digits,
                    columns,
                    range.column,
                    n,
                );
            }
        }
        for group in &self.flags {
            let mut destinations = Self::destinations(output, &group.destinations);
            for range in &group.ranges {
                Self::indexed_flags(
                    range.table,
                    &mut destinations,
                    digits,
                    columns,
                    &range.columns[..range.count],
                    n,
                );
            }
        }
    }
}
struct Pass<'a> {
    columns: usize,
    one: GroupViews<'a, 1>,
    two: GroupViews<'a, 2>,
    three: GroupViews<'a, 3>,
    four: GroupViews<'a, 4>,
}
impl<'a> Pass<'a> {
    fn new(plan: &'a Plan) -> Self {
        let one = plan.one.views();
        let two = plan.two.views();
        let three = plan.three.views();
        let four = plan.four.views();
        // The committed digits end before the fetched registers. Decoding the
        // unused suffix would fetch a bytecode row for every cycle in both passes.
        let columns = one
            .digit_columns()
            .max(two.digit_columns())
            .max(three.digit_columns())
            .max(four.digit_columns());
        Self {
            columns,
            one,
            two,
            three,
            four,
        }
    }

    fn digit_scratch_len(&self) -> usize {
        256 * self.columns
    }

    fn tile<const N: usize, S: CycleSource>(
        &self,
        source: &S,
        start: usize,
        len: usize,
        digits: &mut [u16],
        output: &mut [[F128; 256]; N],
    ) {
        let columns = self.columns;
        let digits = if digits.is_empty() {
            &mut digits[..0]
        } else {
            let digits = &mut digits[..len * columns];
            if columns == source.digit_columns() {
                source.digits(start..start + len, digits);
            } else {
                source.digits_prefix(start..start + len, columns, digits);
            }
            digits
        };
        if !self.one.words.is_empty()
            || !self.one.indicators.is_empty()
            || !self.one.flags.is_empty()
        {
            self.one
                .accumulate(source, digits, columns, start, len, output);
        }
        if N >= 2
            && (!self.two.words.is_empty()
                || !self.two.indicators.is_empty()
                || !self.two.flags.is_empty())
        {
            self.two
                .accumulate(source, digits, columns, start, len, output);
        }
        if N >= 3
            && (!self.three.words.is_empty()
                || !self.three.indicators.is_empty()
                || !self.three.flags.is_empty())
        {
            self.three
                .accumulate(source, digits, columns, start, len, output);
        }
        if N >= 4
            && (!self.four.words.is_empty()
                || !self.four.indicators.is_empty()
                || !self.four.flags.is_empty())
        {
            self.four
                .accumulate(source, digits, columns, start, len, output);
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "the caller dispatches exactly N validated outputs with identical geometry"
    )]
    fn run<const N: usize, S: CycleSource>(
        &self,
        source: &S,
        tables: &mut [Vec<F128>],
        chunk: usize,
    ) {
        let tables: &mut [Vec<F128>; N] = tables.try_into().expect("N outputs");
        let mut iterators = tables.each_mut().map(|table| table.chunks_mut(chunk));
        let mut views: Vec<[&mut [F128]; N]> = (0..source.cycles() / chunk)
            .map(|_| std::array::from_fn(|slot| iterators[slot].next().expect("complete chunks")))
            .collect();
        views.par_iter_mut().enumerate().for_each_init(
            || vec![0_u16; self.digit_scratch_len()],
            |digits, (index, outputs)| {
                let start = index * chunk;
                let chunk_len = outputs[0].len();
                let mut tiles = outputs.each_mut().map(|output| output.chunks_mut(256));
                let mut offset = 0;
                while offset < chunk_len {
                    let len = 256.min(chunk_len - offset);
                    let mut output = [[ZERO; 256]; N];
                    self.tile(source, start + offset, len, digits, &mut output);
                    let mut targets: [&mut [F128]; N] =
                        std::array::from_fn(|slot| tiles[slot].next().expect("complete tile"));
                    for (target, column) in targets.iter_mut().zip(&output) {
                        target.copy_from_slice(&column[..len]);
                    }
                    offset += len;
                }
            },
        );
    }
}

/// Build up to four tables `G_i[j] = sum_y weights[i][y] * Bits[y,j]` in one
/// parallel cycle pass. Map ranges are disjoint and cover every nonzero weight.
/// Words span 64 columns, indicators `2^bits - 1`, and flags encode presence.
/// Source immutability and agreement of the map with the committed bits are
/// required of the caller, not checked; the verifier detects a false statement
/// through its final batched check.
pub fn g_pass_digits<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    map: &[ColumnMap],
    weights: &[Vec<F128>],
) -> Result<Vec<Vec<F128>>, ReductionError> {
    let source = trace.source();
    let plan = Plan::compile(source.as_ref(), map, weights)?;
    let mut tables: Vec<Vec<F128>> = (0..weights.len())
        .map(|_| unsafe_allocate_zero_vec(source.cycles()))
        .collect();
    if weights.is_empty() {
        return Ok(tables);
    }
    let chunk = CycleChunks::new(source.cycles().ilog2() as usize, 0)
        .map_err(|_| ReductionError::TableLength {
            table: 0,
            actual: source.cycles(),
            expected: None,
        })?
        .chunk_len();
    let pass = Pass::new(&plan);
    match weights.len() {
        1 => pass.run::<1, _>(source.as_ref(), &mut tables, chunk),
        2 => pass.run::<2, _>(source.as_ref(), &mut tables, chunk),
        3 => pass.run::<3, _>(source.as_ref(), &mut tables, chunk),
        _ => pass.run::<4, _>(source.as_ref(), &mut tables, chunk),
    }
    Ok(tables)
}
