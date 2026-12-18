use std::{
    alloc::{alloc_zeroed, Layout},
    mem::{self, MaybeUninit},
    ptr::NonNull,
    slice,
    sync::Arc,
};

use binary_jolt_arith::{layout::TRACE_ROW_WORDS, BitsRow, LOG_T_MAX, MAX_LOG_SHEETS};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator, ParallelSlice, ParallelSliceMut,
};

use super::{FragmentExpander, SegmentError};

const SHEETS: usize = 1 << MAX_LOG_SHEETS;
const PAD_ROWS: usize = 1 << 16;
type Slots<'a, T> = &'a mut [MaybeUninit<T>];

pub struct ColumnRows<'a, D> {
    words: [&'a mut [MaybeUninit<u64>]; TRACE_ROW_WORDS],
    digits: &'a mut [MaybeUninit<D>],
    bits: [&'a mut [MaybeUninit<BitsRow>]; SHEETS],
    sheets: usize,
    written: usize,
}

impl<D: Copy> ColumnRows<'_, D> {
    fn take(&mut self, count: usize) -> Result<Self, SegmentError> {
        fn split<T>(
            slots: Slots<'_, T>,
            count: usize,
        ) -> Result<(Slots<'_, T>, Slots<'_, T>), SegmentError> {
            slots
                .split_at_mut_checked(count)
                .ok_or(SegmentError::Geometry)
        }

        let mut words = std::array::from_fn(|_| &mut [][..]);
        for (out, slots) in words.iter_mut().zip(&mut self.words) {
            (*out, *slots) = split(mem::take(slots), count)?;
        }
        let mut bits = std::array::from_fn(|_| &mut [][..]);
        for (out, slots) in bits.iter_mut().zip(&mut self.bits).take(self.sheets) {
            (*out, *slots) = split(mem::take(slots), count)?;
        }
        let (digits, tail) = split(mem::take(&mut self.digits), count)?;
        self.digits = tail;
        Ok(Self {
            words,
            digits,
            bits,
            sheets: self.sheets,
            written: 0,
        })
    }

    #[inline(always)]
    pub fn push(
        &mut self,
        words: [u64; TRACE_ROW_WORDS],
        digit: D,
        bits: [BitsRow; SHEETS],
    ) -> Result<(), SegmentError> {
        if self.sheets > 1 {
            self.push_two(words, digit, bits[0], bits[1])
        } else {
            self.push_one(words, digit, bits[0])
        }
    }

    #[inline(always)]
    pub fn push_one(
        &mut self,
        words: [u64; TRACE_ROW_WORDS],
        digit: D,
        bits0: BitsRow,
    ) -> Result<(), SegmentError> {
        if self.sheets != 1 {
            return Err(SegmentError::Geometry);
        }
        let index = self.written;
        let slot = self.digits.get_mut(index).ok_or(SegmentError::Geometry)?;
        let _ = slot.write(digit);
        for (slots, value) in self.words.iter_mut().zip(words) {
            // SAFETY: `take` gives every active column the same length as `digits`.
            let _ = unsafe { slots.get_unchecked_mut(index) }.write(value);
        }
        // SAFETY: `init_columns` enforces `1 <= sheets <= SHEETS` and `take` gives
        // every active sheet column the same length as `digits`.
        let _ = unsafe { self.bits[0].get_unchecked_mut(index) }.write(bits0);
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    pub fn push_two(
        &mut self,
        words: [u64; TRACE_ROW_WORDS],
        digit: D,
        bits0: BitsRow,
        bits1: BitsRow,
    ) -> Result<(), SegmentError> {
        if self.sheets != 2 {
            return Err(SegmentError::Geometry);
        }
        let index = self.written;
        let slot = self.digits.get_mut(index).ok_or(SegmentError::Geometry)?;
        let _ = slot.write(digit);
        for (slots, value) in self.words.iter_mut().zip(words) {
            // SAFETY: `take` gives every active column the same length as `digits`.
            let _ = unsafe { slots.get_unchecked_mut(index) }.write(value);
        }
        // SAFETY: `sheets == 2` gives `bits[0]` the same length as `digits`.
        let _ = unsafe { self.bits[0].get_unchecked_mut(index) }.write(bits0);
        // SAFETY: `sheets == 2` gives `bits[1]` the same length as `digits`.
        let _ = unsafe { self.bits[1].get_unchecked_mut(index) }.write(bits1);
        self.written += 1;
        Ok(())
    }

    fn pad(self, fills: [Option<u64>; TRACE_ROW_WORDS], digit: D, bits: [BitsRow; SHEETS])
    where
        D: Send,
    {
        let remaining = self.digits.len();
        if remaining == 0 {
            return;
        }
        let Self {
            words: mut word_cols,
            mut digits,
            bits: mut bit_cols,
            sheets,
            ..
        } = self;
        let mut chunks = Vec::with_capacity(remaining.div_ceil(PAD_ROWS));
        let mut left = remaining;
        while left != 0 {
            let take = left.min(PAD_ROWS);
            let mut w: [Slots<'_, u64>; TRACE_ROW_WORDS] = std::array::from_fn(|_| &mut [][..]);
            for (out, slots) in w.iter_mut().zip(&mut word_cols) {
                (*out, *slots) = mem::take(slots).split_at_mut(take);
            }
            let (d, rest) = mem::take(&mut digits).split_at_mut(take);
            digits = rest;
            let mut b: [Slots<'_, BitsRow>; SHEETS] = std::array::from_fn(|_| &mut [][..]);
            for (out, slots) in b.iter_mut().zip(&mut bit_cols).take(sheets) {
                (*out, *slots) = mem::take(slots).split_at_mut(take);
            }
            chunks.push((w, d, b));
            left -= take;
        }
        chunks
            .into_par_iter()
            .for_each_with(digit, |digit, (w, d, b)| {
                for (slots, fill) in w.into_iter().zip(fills) {
                    if let Some(value) = fill {
                        slots.fill(MaybeUninit::new(value));
                    }
                }
                d.fill(MaybeUninit::new(*digit));
                for (slots, value) in b.into_iter().zip(bits).take(sheets) {
                    slots.fill(MaybeUninit::new(value));
                }
            });
    }
}

pub type ColumnBuffers<D> = ([Vec<u64>; TRACE_ROW_WORDS], Vec<D>, Arc<[BitsRow]>);

/// Incremental column buffer that writes disjoint contiguous row batches in
/// parallel across Rayon workers and finalizes with optional tail padding.
pub struct StreamingColumns<D> {
    words: [Vec<u64>; TRACE_ROW_WORDS],
    digits: Vec<D>,
    bits: Arc<[MaybeUninit<BitsRow>]>,
    cycles: usize,
    sheets: usize,
    written: usize,
}

impl<D: Copy + Send + Sync> StreamingColumns<D> {
    pub fn new(cycles: usize, sheets: usize) -> Result<Self, SegmentError> {
        if cycles > 1 << LOG_T_MAX || !(1..=SHEETS).contains(&sheets) {
            return Err(SegmentError::Geometry);
        }
        let total_bits = cycles.checked_mul(sheets).ok_or(SegmentError::Geometry)?;
        let bits = Arc::<[BitsRow]>::new_uninit_slice(total_bits);
        let mut words: [Vec<u64>; TRACE_ROW_WORDS] = std::array::from_fn(|_| Vec::new());
        for column in &mut words {
            *column = zeroed_word_capacity(cycles)?;
        }
        let mut digits = Vec::new();
        digits
            .try_reserve_exact(cycles)
            .map_err(|_| SegmentError::Geometry)?;
        Ok(Self {
            words,
            digits,
            bits,
            cycles,
            sheets,
            written: 0,
        })
    }

    pub const fn written(&self) -> usize {
        self.written
    }

    pub const fn cycles(&self) -> usize {
        self.cycles
    }

    pub fn write_batch<T, R, E>(
        &mut self,
        tasks: Vec<(usize, T)>,
        write: impl Fn(T, &mut ColumnRows<'_, D>) -> Result<R, E> + Send + Sync,
    ) -> Result<Vec<R>, E>
    where
        T: Send,
        R: Send,
        E: From<SegmentError> + Send,
    {
        let batch_rows = tasks
            .iter()
            .try_fold(0_usize, |total, (count, _)| total.checked_add(*count))
            .ok_or(SegmentError::Geometry)?;
        let start = self.written;
        let end = start
            .checked_add(batch_rows)
            .ok_or(SegmentError::Geometry)?;
        if end > self.cycles {
            return Err(SegmentError::Geometry.into());
        }
        if batch_rows == 0 {
            return Ok(Vec::new());
        }
        let mut out = ColumnRows {
            words: self
                .words
                .each_mut()
                .map(|column| &mut column.spare_capacity_mut()[start..end]),
            digits: &mut self.digits.spare_capacity_mut()[start..end],
            bits: std::array::from_fn(|_| &mut [][..]),
            sheets: self.sheets,
            written: 0,
        };
        let mut unassigned = Arc::get_mut(&mut self.bits).ok_or(SegmentError::Geometry)?;
        for sheet in &mut out.bits[..self.sheets] {
            let (full, rest) = unassigned.split_at_mut(self.cycles);
            *sheet = &mut full[start..end];
            unassigned = rest;
        }
        let tasks = tasks
            .into_iter()
            .map(|(count, task)| Ok((task, out.take(count)?)))
            .collect::<Result<Vec<_>, E>>()?;
        let results = tasks
            .into_par_iter()
            .map(|(task, mut rows)| {
                let result = write(task, &mut rows)?;
                if rows.written != rows.digits.len() {
                    return Err(SegmentError::Geometry.into());
                }
                Ok(result)
            })
            .collect::<Result<Vec<_>, E>>()?;
        self.written = end;
        Ok(results)
    }

    pub fn repack_written_single_sheet(
        &mut self,
        inc_col: usize,
        repack: impl Fn(&mut D, u64, &mut BitsRow) + Send + Sync,
    ) -> Result<(), SegmentError> {
        if self.sheets != 1 || inc_col >= TRACE_ROW_WORDS {
            return Err(SegmentError::Geometry);
        }
        let n = self.written;
        if n == 0 {
            return Ok(());
        }
        let bits_uninit = Arc::get_mut(&mut self.bits).ok_or(SegmentError::Geometry)?;
        // SAFETY: `write_batch` advances `self.written` only after every task
        // initializes its entire disjoint sub-slice of `words`, `digits`, and `bits`.
        // The three allocations are disjoint, and `MaybeUninit<BitsRow>` has the
        // same layout as `BitsRow`.
        let (digits, inc, bits) = unsafe {
            (
                slice::from_raw_parts_mut(self.digits.as_mut_ptr(), n),
                slice::from_raw_parts(self.words[inc_col].as_ptr(), n),
                slice::from_raw_parts_mut(bits_uninit.as_mut_ptr().cast::<BitsRow>(), n),
            )
        };
        digits
            .par_iter_mut()
            .zip(inc.par_iter())
            .zip(bits.par_iter_mut())
            .for_each(|((digit, &inc_word), bits_row)| repack(digit, inc_word, bits_row));
        Ok(())
    }

    pub fn finish(
        mut self,
        padding: Option<([u64; TRACE_ROW_WORDS], D, [BitsRow; SHEETS])>,
    ) -> Result<ColumnBuffers<D>, SegmentError> {
        if self.written < self.cycles {
            let Some((pad_words, pad_digit, pad_bits)) = padding else {
                return Err(SegmentError::Geometry);
            };
            let fills = pad_words.map(|value| (value != 0).then_some(value));
            let start = self.written;
            let end = self.cycles;
            let mut tail = ColumnRows {
                words: self
                    .words
                    .each_mut()
                    .map(|column| &mut column.spare_capacity_mut()[start..end]),
                digits: &mut self.digits.spare_capacity_mut()[start..end],
                bits: std::array::from_fn(|_| &mut [][..]),
                sheets: self.sheets,
                written: 0,
            };
            let mut unassigned = Arc::get_mut(&mut self.bits).ok_or(SegmentError::Geometry)?;
            for sheet in &mut tail.bits[..self.sheets] {
                let (full, rest) = unassigned.split_at_mut(self.cycles);
                *sheet = &mut full[start..end];
                unassigned = rest;
            }
            tail.pad(fills, pad_digit, pad_bits);
        }
        // SAFETY: `0..self.written` was initialized by `write_batch`, and
        // `self.written..self.cycles` was initialized by `pad` (with zero-value
        // word columns already zeroed by `zeroed_word_capacity`).
        let bits = unsafe {
            for column in &mut self.words {
                column.set_len(self.cycles);
            }
            self.digits.set_len(self.cycles);
            self.bits.assume_init()
        };
        Ok((self.words, self.digits, bits))
    }
}

fn zeroed_word_capacity(cycles: usize) -> Result<Vec<u64>, SegmentError> {
    let layout = Layout::array::<u64>(cycles).map_err(|_| SegmentError::Geometry)?;
    if layout.size() == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: The checked array layout has nonzero size.
    let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(SegmentError::Geometry)?;
    // SAFETY: The global allocator returned exactly the layout for this capacity.
    // Keep length zero so the writer sees the whole allocation as spare capacity.
    Ok(unsafe { Vec::from_raw_parts(ptr.cast::<u64>().as_ptr(), 0, cycles) })
}

impl FragmentExpander {
    /// Writes task rows directly into the final columns and pads the remaining rows.
    pub fn init_columns<D, T, R, E>(
        &self,
        cycles: usize,
        sheets: usize,
        tasks: Vec<(usize, T)>,
        padding: Option<([u64; TRACE_ROW_WORDS], D, [BitsRow; SHEETS])>,
        write: impl Fn(&Self, T, &mut ColumnRows<'_, D>) -> Result<R, E> + Send + Sync,
    ) -> Result<(ColumnBuffers<D>, Vec<R>), E>
    where
        D: Copy + Send + Sync,
        T: Send,
        R: Send,
        E: From<SegmentError> + Send,
    {
        self.init_columns_reusing(cycles, sheets, None, tasks, padding, write)
    }

    /// Like [`Self::init_columns`], overwriting any reusable storage from an earlier expansion.
    pub fn init_columns_reusing<D, T, R, E>(
        &self,
        cycles: usize,
        sheets: usize,
        spare: Option<ColumnBuffers<D>>,
        tasks: Vec<(usize, T)>,
        padding: Option<([u64; TRACE_ROW_WORDS], D, [BitsRow; SHEETS])>,
        write: impl Fn(&Self, T, &mut ColumnRows<'_, D>) -> Result<R, E> + Send + Sync,
    ) -> Result<(ColumnBuffers<D>, Vec<R>), E>
    where
        D: Copy + Send + Sync,
        T: Send,
        R: Send,
        E: From<SegmentError> + Send,
    {
        if cycles > 1 << LOG_T_MAX || !(1..=SHEETS).contains(&sheets) {
            return Err(SegmentError::Geometry.into());
        }
        let assigned = tasks
            .iter()
            .try_fold(0_usize, |total, (count, _)| total.checked_add(*count));
        if assigned.is_none_or(|n| n > cycles || (n != cycles && padding.is_none())) {
            return Err(SegmentError::Geometry.into());
        }
        let rows = cycles.checked_mul(sheets).ok_or(SegmentError::Geometry)?;
        let (mut words, mut digits, mut bits) = spare.unwrap_or_default();
        let reuse_bits = bits.len() == rows && Arc::get_mut(&mut bits).is_some();
        let allocation = tracing::info_span!(
            "trace.expand.column_alloc",
            rows,
            reuse_bits,
            reuse_digits = digits.capacity() >= cycles,
            reuse_words = words
                .iter()
                .filter(|word| word.capacity() >= cycles)
                .count(),
        )
        .entered();
        let mut bits = if reuse_bits {
            let raw = Arc::into_raw(bits) as *const [MaybeUninit<BitsRow>];
            // SAFETY: No other strong or weak references exist. MaybeUninit preserves
            // the element layout and the slice cast preserves the length.
            unsafe { Arc::from_raw(raw) }
        } else {
            drop(bits);
            Arc::<[BitsRow]>::new_uninit_slice(rows)
        };
        let mut fills = padding
            .as_ref()
            .map_or([None; TRACE_ROW_WORDS], |(values, ..)| values.map(Some));
        for (column, fill) in words.iter_mut().zip(&mut fills) {
            column.clear();
            if column.capacity() >= cycles {
                // Even zero padding must overwrite the previous trace.
                continue;
            }
            if assigned != Some(cycles) && *fill == Some(0) {
                *column = zeroed_word_capacity(cycles)?;
                *fill = None;
            } else {
                column
                    .try_reserve_exact(cycles)
                    .map_err(|_| SegmentError::Geometry)?;
            }
        }
        digits.clear();
        digits
            .try_reserve_exact(cycles)
            .map_err(|_| SegmentError::Geometry)?;
        drop(allocation);
        let mut out = ColumnRows {
            words: words
                .each_mut()
                .map(|column| &mut column.spare_capacity_mut()[..cycles]),
            digits: &mut digits.spare_capacity_mut()[..cycles],
            bits: std::array::from_fn(|_| &mut [][..]),
            sheets,
            written: 0,
        };
        let mut unassigned = Arc::get_mut(&mut bits).ok_or(SegmentError::Geometry)?;
        for sheet in &mut out.bits[..sheets] {
            (*sheet, unassigned) = unassigned.split_at_mut(cycles);
        }
        let tasks = tasks
            .into_iter()
            .map(|(count, task)| Ok((task, out.take(count)?)))
            .collect::<Result<Vec<_>, E>>()?;
        let results = if let Some((_, pad_digit, pad_bits)) = padding {
            let (results, ()) = rayon::join(
                || {
                    tasks
                        .into_par_iter()
                        .map(|(task, mut rows)| {
                            let result = write(self, task, &mut rows)?;
                            if rows.written != rows.digits.len() {
                                return Err(SegmentError::Geometry.into());
                            }
                            Ok(result)
                        })
                        .collect::<Result<Vec<_>, E>>()
                },
                || out.pad(fills, pad_digit, pad_bits),
            );
            results?
        } else {
            if !out.digits.is_empty() {
                return Err(SegmentError::Geometry.into());
            }
            tasks
                .into_par_iter()
                .map(|(task, mut rows)| {
                    let result = write(self, task, &mut rows)?;
                    if rows.written != rows.digits.len() {
                        return Err(SegmentError::Geometry.into());
                    }
                    Ok(result)
                })
                .collect::<Result<Vec<_>, E>>()?
        };
        // SAFETY: Every task covers a disjoint contiguous range and starts with
        // equal-length columns. `push` fills one slot per column, and the task
        // returns its result only after the range is full. `pad` skips only
        // tails initialized by `zeroed_word_capacity`, with no reallocation.
        let bits = unsafe {
            for column in &mut words {
                column.set_len(cycles);
            }
            digits.set_len(cycles);
            bits.assume_init()
        };
        Ok(((words, digits, bits), results))
    }
}

/// Allocates a demand-zeroed `Arc<[BitsRow]>` of length `rows_needed` and copies
/// `source` into its prefix, leaving trailing growth-sheet rows untouched.
pub fn copy_zeroed_bits(source: &[BitsRow], rows_needed: usize) -> Arc<[BitsRow]> {
    const COPY_CHUNK: usize = 8192;
    let mut out = Arc::<[BitsRow]>::new_zeroed_slice(rows_needed);
    if let Some(slots) = Arc::get_mut(&mut out) {
        let copy_len = source.len().min(rows_needed);
        if copy_len < COPY_CHUNK * 2 {
            let _ = slots[..copy_len].write_copy_of_slice(&source[..copy_len]);
        } else {
            slots[..copy_len]
                .par_chunks_mut(COPY_CHUNK)
                .zip(source[..copy_len].par_chunks(COPY_CHUNK))
                .for_each(|(dst, src)| {
                    let _ = dst.write_copy_of_slice(src);
                });
        }
    }
    // SAFETY: `new_zeroed_slice` zero-initializes every `[u64; 4]` element, and
    // the prefix was overwritten with initialized `BitsRow` values.
    unsafe { out.assume_init() }
}
