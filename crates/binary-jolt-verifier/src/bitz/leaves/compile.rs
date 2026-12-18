use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::{View, Width};
use binary_jolt_isa::BigintFlavour;
use jolt_field::{Field, Zero, F128};
use std::ops::Range;

use super::{CompiledClaim, LeavesError, Piece, PieceClass, PieceWeight};
use crate::bitz::bridge::bigint::ram_offsets;
use crate::bitz::bridge::claims::SourceId;
use crate::bitz::bridge::weights::{
    dummy_mass, Omega, OmegaTensor, TableBits, COMPACT_TENSOR_LOG_LIMIT,
};
use crate::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
use crate::bitz::piop::{Block, ClassKind, IntegerLayout, Rectangle};
use crate::bitz::plan::{Levels, R_LOG_LIMIT};
use crate::field::add_product;
use crate::points::eq_index;

#[cfg(all(test, feature = "test-utils"))]
mod bigint_tests;
mod rect;
mod shared;
mod sizes;
#[cfg(feature = "test-utils")]
pub(super) use shared::sources as original_sources;

use crate::bitz::bridge::verify::CompactTensorSize;
use crate::bitz::bridge::weights::{term_charge, TermBudget, MAX_TERMS};
#[cfg(feature = "test-utils")]
pub(super) use sizes::bigint_terms;
use sizes::original_sizes;

#[derive(Clone, Copy)]
struct SourceSize {
    class: PieceClass,
    terms: usize,
    bytes: usize,
}

impl SourceSize {
    fn empty(class: PieceClass) -> Self {
        Self {
            class,
            terms: 0,
            bytes: 0,
        }
    }

    fn add_rectangle(
        &mut self,
        rectangle: &Rectangle,
        capacity: u32,
        bits: TableBits,
        row_logs: &[usize],
    ) -> Result<(), LeavesError> {
        let height = capacity.checked_ilog2().ok_or(LeavesError::Dimension)? as usize;
        for &row_log in row_logs {
            let low_log = rectangle_low_log(row_log, rectangle.log_width, height);
            let window_log = window_log(bits, low_log).ok_or(LeavesError::Weight)?;
            let windows = 1 << (low_log - window_log);
            let size = CompactTensorSize::new(bits, window_log, height - window_log)
                .ok_or(LeavesError::Weight)?;
            let windows = term_charge(capacity, windows).map_err(|_| LeavesError::Weight)?;
            self.terms = self.terms.checked_add(windows).ok_or(LeavesError::Weight)?;
            if self.terms > MAX_TERMS {
                return Err(LeavesError::Weight);
            }
            self.bytes = windows
                .checked_mul(size.bytes)
                .and_then(|bytes| bytes.checked_add(self.bytes))
                .ok_or(LeavesError::Weight)?;
        }
        Ok(())
    }
}

fn bigint_sizes<'a>(
    block: &Block,
    capacity: u32,
    rectangles: impl IntoIterator<Item = &'a Rectangle>,
    row_logs: &[usize],
    mut visit: impl FnMut(BigintChunk, usize),
) -> Result<Vec<SourceSize>, LeavesError> {
    let class = block.bigint().ok_or(LeavesError::Dimension)?;
    let mut pieces: Vec<SourceSize> = Vec::new();
    let mut budget = TermBudget::default();
    for rectangle in rectangles {
        for chunk in BigintChunk::for_rectangle(class, rectangle) {
            let chunk = chunk?;
            let mut size = SourceSize::empty(chunk.class(class.ordinal()));
            size.add_rectangle(rectangle, capacity, chunk.bits(), row_logs)?;
            visit(chunk, size.terms);
            if pieces.last().is_none_or(|piece| piece.class != size.class) {
                budget = TermBudget::default();
                pieces.push(SourceSize::empty(size.class));
            }
            let piece = pieces.last_mut().ok_or(LeavesError::Weight)?;
            budget.add(size.terms).ok_or(LeavesError::Weight)?;
            let lists = match chunk {
                BigintChunk::Ram { source, .. } => ram_offsets(class.flavour(), source)
                    .ok_or(LeavesError::Weight)?
                    .len(),
                BigintChunk::Advice { .. } => 1,
            };
            piece.terms = budget.total_for(lists).ok_or(LeavesError::Weight)?;
            piece.bytes = piece
                .bytes
                .checked_add(size.bytes)
                .ok_or(LeavesError::Weight)?;
        }
    }
    Ok(pieces)
}

pub fn rectangle_bits(rectangle: &Rectangle, view: &View, width: Width) -> Range<u32> {
    let start = rectangle.first_bit.saturating_sub(view.offset);
    let end = (u64::from(rectangle.first_bit) + (1u64 << rectangle.log_width))
        .saturating_sub(u64::from(view.offset))
        .min(u64::from(view.kind.width(width))) as u32;
    start..end
}

#[derive(Clone, Copy)]
pub enum BigintChunk {
    Ram { source: SourceId, offset: usize },
    Advice { first_bit: u32, bits: TableBits },
}

impl BigintChunk {
    pub fn for_rectangle<'a>(
        class: &'a BigintClass,
        rectangle: &'a Rectangle,
    ) -> impl Iterator<Item = Result<Self, LeavesError>> + 'a {
        let end = (rectangle.first_bit + (1 << rectangle.log_width)).min(class.logical_bits());
        let ram_bits = class.logical_bits() - class.hint_bits();
        (rectangle.first_bit..end)
            .step_by(u64::BITS as usize)
            .map(move |first_bit| {
                let bits = match (end - first_bit).min(u64::BITS) {
                    1 => TableBits::Scalar,
                    u64::BITS => TableBits::Word,
                    _ => return Err(LeavesError::Dimension),
                };
                if !first_bit.is_multiple_of(u64::BITS) {
                    return Err(LeavesError::Dimension);
                }
                if first_bit >= ram_bits {
                    return Ok(Self::Advice { first_bit, bits });
                }
                if bits != TableBits::Word {
                    return Err(LeavesError::Dimension);
                }
                let source = if first_bit < ram_bits - class.width() {
                    SourceId::RamPre
                } else {
                    SourceId::RamPost
                };
                Ok(Self::Ram {
                    source,
                    offset: (first_bit / u64::BITS) as usize,
                })
            })
    }

    pub fn class(self, ordinal: usize) -> PieceClass {
        match self {
            Self::Ram { source, .. } => PieceClass::BigintNative { ordinal, source },
            Self::Advice { first_bit, bits } => PieceClass::BigintAdvice {
                ordinal,
                first_bit,
                bits,
            },
        }
    }

    pub fn bits(self) -> TableBits {
        match self {
            Self::Ram { .. } => TableBits::Word,
            Self::Advice { bits, .. } => bits,
        }
    }

    pub fn first_bit(self) -> u32 {
        match self {
            Self::Ram { offset, .. } => offset as u32 * u64::BITS,
            Self::Advice { first_bit, .. } => first_bit,
        }
    }

    fn weight(self, piece: &mut Piece) -> Result<&mut Omega, LeavesError> {
        match (&mut piece.weight, self) {
            (PieceWeight::Original(weight), Self::Advice { .. }) => Ok(weight),
            (PieceWeight::Offsets(weights), Self::Ram { offset, .. }) => {
                let first = weights.first().map_or(offset, |&(position, _)| position);
                let index = offset.checked_sub(first).ok_or(LeavesError::Weight)?;
                if index == weights.len() {
                    weights.push((offset, Omega::default()));
                }
                weights
                    .get_mut(index)
                    .map(|(_, weight)| weight)
                    .ok_or(LeavesError::Weight)
            }
            _ => Err(LeavesError::Weight),
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
pub(super) fn classes(
    layout: &IntegerLayout,
    levels: &Levels,
    terms: &[TensorTerm],
) -> Result<Vec<PieceClass>, LeavesError> {
    let tables = terms.iter().map(|term| (term.table, term.rows.len()));
    claim_classes(layout, levels, tables)
}

struct Term<R, C> {
    table: usize,
    rows: R,
    columns: C,
}

pub(super) fn classes_for_tables(
    layout: &IntegerLayout,
    levels: &Levels,
    tables: impl IntoIterator<Item = usize>,
    original_row_logs: &[usize],
) -> Result<Vec<PieceClass>, LeavesError> {
    let mut out = Vec::new();
    let mut seen = Vec::new();
    let auxiliary = levels.aux_layout();
    for table in tables {
        if seen.contains(&table) {
            continue;
        }
        seen.push(table);
        let keys = if table == 0 {
            if levels
                .first()
                .is_none_or(|first| usize::from(first.n()) != layout.log_bits())
            {
                return Err(LeavesError::Dimension);
            }
            original_sizes(layout, original_row_logs)?
                .into_iter()
                .map(|source| source.class)
                .collect()
        } else {
            if auxiliary.tables().get(table - 1).is_none() {
                return Err(LeavesError::Table);
            }
            vec![PieceClass::Auxiliary(table)]
        };
        out.extend(keys);
    }
    Ok(out)
}

pub(super) fn claim_classes(
    layout: &IntegerLayout,
    levels: &Levels,
    tables: impl Iterator<Item = (usize, usize)> + Clone,
) -> Result<Vec<PieceClass>, LeavesError> {
    let row_logs = tables
        .clone()
        .filter_map(|(table, rows)| (table == 0).then_some(rows))
        .map(|rows| {
            if !rows.is_power_of_two() || rows > 1 << R_LOG_LIMIT {
                return Err(LeavesError::Dimension);
            }
            Ok(rows.trailing_zeros() as usize)
        })
        .collect::<Result<Vec<_>, _>>()?;
    classes_for_tables(layout, levels, tables.map(|(table, _)| table), &row_logs)
}

pub fn rectangle_low_log(row_log: usize, log_width: usize, log_height: usize) -> usize {
    row_log.saturating_sub(log_width).min(log_height)
}

fn window_log(bits: TableBits, low_log: usize) -> Option<usize> {
    usize::from(COMPACT_TENSOR_LOG_LIMIT)
        .checked_sub(bits.width().trailing_zeros() as usize)
        .map(|limit| limit.min(low_log))
}

/// One rectangle's record coordinates remaining after the row table has
/// consumed its low record bits. All fixed offset coordinates are absorbed
/// into `fixed`; bit coordinates above the row table remain per-bit factors.
struct RectangleWeight<'a> {
    rows: &'a [F128],
    rectangle: &'a Rectangle,
    low_log: usize,
    point: &'a [F128],
    fixed: F128,
    bit_scales: Vec<F128>,
    row_log: usize,
}

impl<'a> RectangleWeight<'a> {
    fn new(
        rows: &'a [F128],
        columns: &'a [F128],
        rectangle: &'a Rectangle,
        log_height: usize,
    ) -> Result<Self, LeavesError> {
        let row_log = rows.len().trailing_zeros() as usize;
        let low_log = rectangle_low_log(row_log, rectangle.log_width, log_height);
        let bit_column_count = rectangle.log_width.saturating_sub(row_log);
        let record_column_end = bit_column_count + log_height - low_log;
        let bit_columns = columns
            .get(..bit_column_count)
            .ok_or(LeavesError::Dimension)?;
        let point = columns
            .get(bit_column_count..record_column_end)
            .ok_or(LeavesError::Dimension)?;
        let fixed_columns = columns
            .get(record_column_end..)
            .ok_or(LeavesError::Dimension)?;
        let fixed = eq_index(
            fixed_columns,
            (rectangle.offset >> row_log.max(rectangle.log_size)) as usize,
        )
        .map_err(|_| LeavesError::Dimension)?;
        let bit_scales = if bit_columns.is_empty() {
            Vec::new()
        } else {
            crate::points::equality_table(bit_columns).map_err(|_| LeavesError::Dimension)?
        };
        Ok(Self {
            rows,
            rectangle,
            low_log,
            point,
            fixed,
            bit_scales,
            row_log,
        })
    }

    #[inline]
    fn bit_scale(&self, local_bit: usize) -> Result<F128, LeavesError> {
        if self.bit_scales.is_empty() {
            return Ok(F128::from_raw(1));
        }
        self.bit_scales
            .get(local_bit >> self.row_log)
            .copied()
            .ok_or(LeavesError::Dimension)
    }

    fn bigint_windows(
        &self,
        local_first: usize,
        bits: TableBits,
        dummy_word: u64,
        suffix: &mut DummySuffix,
        rank_start: usize,
        target: &mut Omega,
    ) -> Result<(), LeavesError> {
        let width = bits.width();
        let window_log = window_log(bits, self.low_log).ok_or(LeavesError::Weight)?;
        let records = 1 << window_log;
        let stride = 1 << self.rectangle.log_width;
        let mask = self.rows.len() - 1;
        let base = (self.rectangle.offset as usize + local_first) & mask;
        let mut dummy_weights = [F128::zero(); 2];
        let [next, current] = &mut dummy_weights;

        // Aligned words inside one row page share all of their column factors.
        let scale = if width <= self.rows.len() {
            let split_log = self.low_log - window_log;
            let count = 1 << split_log;
            let scale = self.fixed * self.bit_scale(local_first)?;
            let weights = WindowWeights {
                rank_start,
                bits,
                point: self.point,
                scale,
                split_log,
            };
            for window in 0..count {
                let mut values = Vec::with_capacity(records * width);
                for record in window * records..(window + 1) * records {
                    let start = (base + record * stride) & mask;
                    let row = self
                        .rows
                        .get(start..start + width)
                        .ok_or(LeavesError::Weight)?;
                    values.extend_from_slice(row);
                    if dummy_word != 0 {
                        let weight = if record < suffix.live_low {
                            &mut *next
                        } else {
                            &mut *current
                        };
                        *weight += bigint_dummy_weight(row, dummy_word)?;
                    }
                }
                weights.push(target, window, values)?;
            }
            scale
        } else {
            // The word spans row pages, so no record coordinate is in the table.
            let mut values = Vec::with_capacity(width);
            for bit in (0..width).step_by(self.rows.len()) {
                let scale = self.bit_scale(local_first + bit)?;
                values.extend(self.rows.iter().map(|&row| scale * row));
            }
            let weight = if suffix.live_low == 0 { current } else { next };
            *weight = bigint_dummy_weight(&values, dummy_word)?;
            let scale = self.fixed;
            WindowWeights {
                rank_start,
                bits,
                point: self.point,
                scale,
                split_log: 0,
            }
            .push(target, 0, values)?;
            scale
        };
        if dummy_word != 0 {
            for (total, weight) in suffix.weights.iter_mut().zip(dummy_weights) {
                *total = add_product(*total, scale, weight);
            }
        }
        Ok(())
    }
}

fn bigint_dummy_weight(row: &[F128], mut word: u64) -> Result<F128, LeavesError> {
    let mut weight = F128::zero();
    while word != 0 {
        weight += *row
            .get(word.trailing_zeros() as usize)
            .ok_or(LeavesError::Weight)?;
        word &= word - 1;
    }
    Ok(weight)
}

struct DummySuffix {
    live_high: usize,
    live_low: usize,
    weights: [F128; 2],
}

impl DummySuffix {
    fn new(live: usize, low_log: usize) -> Self {
        Self {
            live_high: live >> low_log,
            live_low: live & ((1 << low_log) - 1),
            weights: [F128::zero(); 2],
        }
    }

    #[cfg(test)]
    fn add(&mut self, rows: &[F128]) {
        let (prefix, rest) = rows.split_at(self.live_low);
        let [next, current] = &mut self.weights;
        *next += prefix.iter().copied().sum::<F128>();
        *current += rest.iter().copied().sum::<F128>();
    }

    fn evaluate(self, point: &[F128]) -> Result<F128, LeavesError> {
        // For a fixed low row, the live high prefix has one extra row
        // exactly when the low index precedes the cutoff's low bits.
        let capacity = 1 << point.len();
        [self.live_high.saturating_add(1), self.live_high]
            .into_iter()
            .zip(self.weights)
            .try_fold(F128::zero(), |sum, (cutoff, weight)| {
                if weight.is_zero() {
                    return Ok(sum);
                }
                let mass =
                    dummy_mass(point, cutoff.min(capacity)).map_err(|_| LeavesError::Weight)?;
                Ok(add_product(sum, weight, mass))
            })
    }
}

// keep: (c) Dummy suffix matches explicit padded-row interpolation
#[cfg(test)]
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the test uses bounded toy rectangle dimensions"
)]
fn dummy_suffix_matches_enumerating_padded_records() {
    let high = [F128::from_raw(2), F128::from_raw(7), F128::from_raw(19)];
    for low_log in 0..=3 {
        let low_count = 1 << low_log;
        let rows: Vec<_> = (0..low_count)
            .map(|low| F128::from_raw(3 * low as u128 + 11))
            .collect();
        let capacity = low_count << high.len();
        for live in 0..=capacity {
            let mut suffix = DummySuffix::new(live, low_log);
            suffix.add(&rows);
            suffix.add(
                &rows
                    .iter()
                    .map(|&row| row * F128::from_raw(5))
                    .collect::<Vec<_>>(),
            );
            let mut expected = F128::zero();
            for (high_index, mass) in crate::points::equality_table(&high)
                .unwrap()
                .into_iter()
                .enumerate()
            {
                for (low, &row) in rows.iter().enumerate() {
                    if high_index * low_count + low >= live {
                        expected += (row + row * F128::from_raw(5)) * mass;
                    }
                }
            }
            assert_eq!(suffix.evaluate(&high).unwrap(), expected);
        }
    }
}

struct Table {
    class: PieceClass,
    bits: TableBits,
    low_log: usize,
    windows: Vec<Vec<F128>>,
}

impl Table {
    fn new(class: PieceClass, bits: TableBits, low_log: usize) -> Result<Self, LeavesError> {
        let window_log = window_log(bits, low_log).ok_or(LeavesError::Weight)?;
        Ok(Self {
            class,
            bits,
            low_log: window_log,
            windows: (0..1 << (low_log - window_log))
                .map(|_| F128::zeroed_vec(bits.width() << window_log))
                .collect(),
        })
    }

    fn window_tensors(
        self,
        rank_start: usize,
        point: &[F128],
        scale: F128,
        target: &mut Omega,
    ) -> Result<(), LeavesError> {
        let weights = WindowWeights {
            rank_start,
            bits: self.bits,
            point,
            scale,
            split_log: self.windows.len().trailing_zeros() as usize,
        };
        for (window, values) in self.windows.into_iter().enumerate() {
            weights.push(target, window, values)?;
        }
        Ok(())
    }
}

struct WindowWeights<'a> {
    rank_start: usize,
    bits: TableBits,
    point: &'a [F128],
    scale: F128,
    split_log: usize,
}

impl WindowWeights<'_> {
    fn push(
        &self,
        target: &mut Omega,
        window: usize,
        values: Vec<F128>,
    ) -> Result<(), LeavesError> {
        // The low selectors name a subwindow within the span. The start
        // selects that span in the class-local cube.
        let mut point = Vec::with_capacity(self.split_log + self.point.len());
        for bit in 0..self.split_log {
            point.push(F128::from_raw(((window >> bit) & 1) as u128));
        }
        point.extend_from_slice(self.point);
        let mut tensor = OmegaTensor::new(self.rank_start, point, self.bits, values)
            .map_err(|_| LeavesError::Weight)?;
        tensor.coefficient = self.scale;
        target.push_tensor(tensor).map_err(|_| LeavesError::Weight)
    }
}

fn original(
    layout: &IntegerLayout,
    rows: &[F128],
    columns: &[F128],
    pieces: &mut [Piece],
) -> Result<F128, LeavesError> {
    if let Some(width) = layout.shared_width() {
        shared::original(layout, width, rows, columns, pieces)?;
        return Ok(F128::zero());
    }
    let mut bigint_starts = [None; BigintFlavour::COUNT];
    if layout.is_bigint() {
        for (index, piece) in pieces.iter().enumerate() {
            if let PieceClass::BigintNative {
                ordinal,
                source: SourceId::RamPre,
            } = piece.class
            {
                *bigint_starts.get_mut(ordinal).ok_or(LeavesError::Weight)? = Some(index);
            }
        }
    }
    let mut constant = F128::zero();
    for rectangle in layout.rectangles() {
        let block = layout
            .blocks()
            .get(rectangle.block)
            .ok_or(LeavesError::Dimension)?;
        let rank_start = usize::try_from(layout.rank_start(rectangle.block))
            .map_err(|_| LeavesError::Dimension)?;
        let opcode = match block.kind {
            ClassKind::Bigint(class) => {
                let start = bigint_starts
                    .get(class.ordinal())
                    .copied()
                    .flatten()
                    .ok_or(LeavesError::Weight)?;
                let class_pieces = pieces.get_mut(start..).ok_or(LeavesError::Weight)?;
                constant +=
                    bigint_original(rectangle, block, rank_start, rows, columns, class_pieces)?;
                continue;
            }
            ClassKind::M(opcode) => opcode,
        };
        let live = usize::try_from(block.records).map_err(|_| LeavesError::Dimension)?;
        let weights = RectangleWeight::new(rows, columns, rectangle, block.log_capacity)?;
        let mut suffix = DummySuffix::new(live, weights.low_log);
        let mut tables: Vec<Table> = Vec::new();
        rect::fill_m_rectangle(opcode, rectangle, &weights, &mut suffix, &mut tables)?;
        constant = add_product(constant, weights.fixed, suffix.evaluate(weights.point)?);
        for table in tables {
            let piece = pieces
                .iter_mut()
                .find(|piece| piece.class == table.class)
                .ok_or(LeavesError::Weight)?;
            let PieceWeight::Original(weight) = &mut piece.weight else {
                return Err(LeavesError::Weight);
            };
            table.window_tensors(rank_start, weights.point, weights.fixed, weight)?;
        }
    }
    Ok(constant)
}

fn bigint_original(
    rectangle: &Rectangle,
    block: &Block,
    rank_start: usize,
    rows: &[F128],
    columns: &[F128],
    pieces: &mut [Piece],
) -> Result<F128, LeavesError> {
    let class = block.bigint().ok_or(LeavesError::Dimension)?;
    let dummy = class.dummy();
    let weights = RectangleWeight::new(rows, columns, rectangle, block.log_capacity)?;
    let mut suffix = DummySuffix::new(block.records as usize, weights.low_log);
    for chunk in BigintChunk::for_rectangle(class, rectangle) {
        let chunk = chunk?;
        let bits = chunk.bits();
        let dummy_word = *dummy
            .logical_words()
            .get((chunk.first_bit() / u64::BITS) as usize)
            .ok_or(LeavesError::Dimension)?;
        let dummy_word = dummy_word & (u64::MAX >> (u64::BITS as usize - bits.width()));
        let local_first = (chunk.first_bit() - rectangle.first_bit) as usize;
        // The catalogue places the two RAM groups before the advice words.
        // original_sizes visits each class in increasing first_bit order.
        let index = match chunk {
            BigintChunk::Ram { source, .. } => usize::from(source == SourceId::RamPost),
            BigintChunk::Advice { first_bit, .. } => {
                let ram_bits = class.logical_bits() - class.hint_bits();
                2 + ((first_bit - ram_bits) / u64::BITS) as usize
            }
        };
        let target = chunk.weight(pieces.get_mut(index).ok_or(LeavesError::Weight)?)?;
        weights.bigint_windows(
            local_first,
            bits,
            dummy_word,
            &mut suffix,
            rank_start,
            target,
        )?;
    }
    suffix.evaluate(weights.point)
}

#[cfg(any(test, feature = "test-utils"))]
pub(super) fn borrowed_claim(
    layout: &IntegerLayout,
    levels: &Levels,
    terms: &[TensorTerm],
    value: F128,
) -> Result<CompiledClaim, LeavesError> {
    let classes = classes(layout, levels, terms)?;
    let terms = terms.iter().map(|term| Term {
        table: term.table,
        rows: term.rows.as_slice(),
        columns: term.columns.as_slice(),
    });
    claim(layout, levels, &classes, terms, value)
}

fn claim<R: AsRef<[F128]> + Into<Vec<F128>>, C: AsRef<[F128]> + Into<Vec<F128>>>(
    layout: &IntegerLayout,
    levels: &Levels,
    classes: &[PieceClass],
    terms: impl IntoIterator<Item = Term<R, C>>,
    value: F128,
) -> Result<CompiledClaim, LeavesError> {
    let mut pieces = classes.iter().copied().map(Piece::new).collect::<Vec<_>>();
    let mut constant = F128::zero();
    let auxiliary = levels.aux_layout();
    for term in terms {
        let expected = if term.table == 0 {
            layout.log_bits()
        } else {
            auxiliary
                .tables()
                .get(term.table - 1)
                .map(|table| usize::from(table.log_bits()))
                .ok_or(LeavesError::Table)?
        };
        let rows = term.rows.as_ref();
        let columns = term.columns.as_ref();
        if !rows.len().is_power_of_two()
            || rows.len() > 1 << R_LOG_LIMIT
            || rows.len().trailing_zeros() as usize + columns.len() != expected
        {
            return Err(LeavesError::Dimension);
        }
        if term.table == 0 {
            constant += original(layout, rows, columns, &mut pieces)?;
        } else {
            let piece = pieces
                .iter_mut()
                .find(|piece| piece.class == PieceClass::Auxiliary(term.table))
                .ok_or(LeavesError::Table)?;
            let PieceWeight::Auxiliary(terms) = &mut piece.weight else {
                return Err(LeavesError::Table);
            };
            terms.push(TensorTerm {
                table: term.table,
                rows: term.rows.into(),
                columns: term.columns.into(),
            });
        }
    }
    Ok(CompiledClaim {
        pieces,
        constant,
        value,
    })
}

fn merge_term<'a>(
    terms: &mut Vec<Term<Vec<F128>, &'a [F128]>>,
    table: usize,
    columns: &'a [F128],
    rows: impl ExactSizeIterator<Item = F128>,
) {
    if let Some(existing) = terms.iter_mut().find(|term| {
        term.table == table && term.rows.len() == rows.len() && term.columns == columns
    }) {
        for (out, row) in existing.rows.iter_mut().zip(rows) {
            *out += row;
        }
    } else {
        terms.push(Term {
            table,
            rows: rows.collect(),
            columns,
        });
    }
}

pub(super) fn from_combined_terms(
    layout: &IntegerLayout,
    levels: &Levels,
    classes: &[PieceClass],
    mut terms: Vec<TensorTerm>,
    value: F128,
) -> Result<CompiledClaim, LeavesError> {
    // Batch::combine_opened emits terms in table order. The preceding
    // level's right leaf and this level's left leaf can have the same point.
    terms.dedup_by(|next, previous| {
        if next.table != previous.table
            || next.rows.len() != previous.rows.len()
            || next.columns != previous.columns
        {
            return false;
        }
        for (out, row) in previous.rows.iter_mut().zip(&next.rows) {
            *out += *row;
        }
        true
    });
    let terms = terms.into_iter().map(|term| Term {
        table: term.table,
        rows: term.rows,
        columns: term.columns,
    });
    claim(layout, levels, classes, terms, value)
}

pub(super) fn combine_equations(
    layout: &IntegerLayout,
    levels: &Levels,
    claims: &[BitClaim],
    coefficients: Vec<F128>,
) -> Result<CompiledClaim, LeavesError> {
    let mut terms: Vec<Term<Vec<F128>, &[F128]>> = Vec::new();
    let mut value = F128::zero();
    for (claim, coefficient) in claims.iter().zip(coefficients) {
        value += coefficient * claim.value;
        // Parity uses Boolean row weights for both the row coefficients and
        // the next table's low bit. Scale those by selection in H.
        let scale = |row: F128| match (claim.kind, row.to_raw()) {
            (ClaimKind::Parity, 0) => F128::zero(),
            (ClaimKind::Parity, 1) => coefficient,
            _ => coefficient * row,
        };
        for term in &claim.terms {
            merge_term(
                &mut terms,
                term.table,
                &term.columns,
                term.rows.iter().copied().map(scale),
            );
        }
    }
    let classes = claim_classes(
        layout,
        levels,
        terms.iter().map(|term| (term.table, term.rows.len())),
    )?;
    claim(layout, levels, &classes, terms, value)
}
