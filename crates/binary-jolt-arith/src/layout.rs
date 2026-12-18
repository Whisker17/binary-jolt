//! Canonical placement of committed columns into 256-column sheets.

#![expect(
    non_snake_case,
    reason = "layout sizing names follow protocol notation"
)]

use crate::{Configuration, DigitZero};
use std::ops::Range;
use thiserror::Error;

/// Number of committed columns in one sheet.
pub const SHEET_COLUMNS: usize = 256;

/// Variables of a column within a sheet: the length of a bit table's column point.
pub const LOG_SHEET_COLUMNS: usize = SHEET_COLUMNS.ilog2() as usize;

/// Words in one sheet row, and RAM words in one row of the static image face.
pub const ROW_WORDS: usize = SHEET_COLUMNS / u64::BITS as usize;

/// Variables of a word within a sheet row.
pub const LOG_ROW_WORDS: usize = ROW_WORDS.ilog2() as usize;

/// Bytes in one RAM word: word `i` is at `LowestAddress + WORD_BYTES * i`.
pub const WORD_BYTES: u64 = 8;

/// Smallest RAM exponent admitted by any configuration.
pub const MIN_LOG_K_RAM: usize = Configuration::RV64I.min_log_ram();

/// Maximum number of sheet variables supported by explicit read-address plans.
pub const MAX_LOG_SHEETS: usize = 1;

/// Largest RAM exponent of the protocol's domain.
pub const MAX_LOG_K_RAM: usize = 32;

/// Largest bytecode exponent of the protocol's domain, with one
/// static sheet; [`Configuration::max_log_bytecode`] gives the per-configuration bound.
pub const MAX_LOG_K_BYTECODE: usize = 28;

/// Widest chunk chosen by the default read-address layout, in digit bits.
pub const MAX_CHUNK_BITS: usize = 5;

/// Widest chunk supported by native execution, in digit bits.
pub const MAX_EXECUTION_CHUNK_BITS: usize = 6;

/// The five execution trace words followed by the increment.
pub const TRACE_ROW_WORDS: usize = 6;

/// Most chunks of one read-address index.
pub const MAX_CHUNKS: usize = 12;

/// Columns before the first read-address chunk: `Inc`, `ShouldBranch`,
/// `JalrLowBit`, the two `Pos` chunks and `KeysDiffer`.
pub const FIXED_COLUMNS: usize = 81;

/// One sheet row: its local column `c` is bit `c mod 64` of word `floor(c/64)`.
pub type BitsRow = [u64; ROW_WORDS];

/// Balanced widths of an index of `bits` bits split into `count` chunks, chunk 0
/// (the lowest bits) first: `bits mod count` chunks of `ceil(bits/count)` bits, then
/// the rest of `floor(bits/count)`. Returns `None` unless `1 <= count <= bits`.
pub fn balanced_widths(bits: usize, count: usize) -> Option<Vec<u8>> {
    let (narrow, wider) = balanced_partition(bits, count)?;
    Some(
        (0..count)
            .map(|chunk| (narrow + usize::from(chunk < wider)) as u8)
            .collect(),
    )
}

pub(crate) fn balanced_partition(bits: usize, count: usize) -> Option<(usize, usize)> {
    if count == 0 || count > bits {
        return None;
    }
    let mut remainder = bits;
    let mut quotient = 0;
    // Align the top bits so the trial divisor fits even at usize::MAX.
    let top = count.leading_zeros() - bits.leading_zeros();
    for shift in (0..=top).rev() {
        let trial = count << shift;
        if let Some(rest) = remainder.checked_sub(trial) {
            remainder = rest;
            quotient |= 1 << shift;
        }
    }
    Some((quotient, remainder))
}

/// Stored indicator columns of a chunk list, `sum (2^k - 1)`.
pub fn width_columns(widths: &[u8]) -> usize {
    widths.iter().map(|&bits| (1_usize << bits) - 1).sum()
}

/// The read-address chunk counts `(d_bytecode, d_ram)`: the least key
/// `(d_bytecode + d_ram, max(d_bytecode, d_ram), columns, d_ram)` over balanced widths
/// of at most [`MAX_CHUNK_BITS`] bits, at most [`MAX_CHUNKS`] chunks per index, and a
/// placement within one sheet. `None` when no pair is admissible.
pub fn chunk_counts(log_K_bytecode: usize, log_K_ram: usize) -> Option<(usize, usize)> {
    chunk_count_candidates(log_K_bytecode, log_K_ram)
        .min()
        .map(|(_, counts)| counts)
}

type ChunkCountCandidate = ((usize, usize, usize, usize), (usize, usize));

pub(crate) fn chunk_count_candidates(
    log_K_bytecode: usize,
    log_K_ram: usize,
) -> impl Iterator<Item = ChunkCountCandidate> {
    let columns = |bits: usize, count: usize| {
        if count > MAX_CHUNKS || bits > count * MAX_CHUNK_BITS {
            return None;
        }
        let (q, r) = balanced_partition(bits, count)?;
        let digit = 1 << q;
        // r wider chunks each add 2^q columns to the narrow total.
        Some(count * (digit - 1) + r * digit)
    };
    let ram = (1..=MAX_CHUNKS.min(log_K_ram))
        .filter_map(move |count| columns(log_K_ram, count).map(|used| (count, used)));
    (1..=MAX_CHUNKS.min(log_K_bytecode))
        .filter_map(move |count| columns(log_K_bytecode, count).map(|used| (count, used)))
        .flat_map(move |(d_bytecode, bytecode)| {
            ram.clone().filter_map(move |(d_ram, ram)| {
                let used = bytecode + ram;
                if FIXED_COLUMNS + used > SHEET_COLUMNS {
                    return None;
                }
                let key = (d_bytecode + d_ram, d_bytecode.max(d_ram), used, d_ram);
                Some((key, (d_bytecode, d_ram)))
            })
        })
}

/// An invalid chunk descriptor, digit, or digit-bit position.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ChunkError {
    #[error("chunk digit width {bits} is outside 1..=6")]
    WidthOutOfRange { bits: u8 },
    #[error("chunk at column {start} with digit width {bits} crosses a sheet boundary")]
    ColumnRangeOutOfRange { start: u16, bits: u8 },
    #[error("chunk digit {digit} does not fit digit width {bits}")]
    DigitOutOfRange { digit: u8, bits: u8 },
    #[error("chunk digit-bit position {bit} is outside digit width {bits}")]
    DigitBitOutOfRange { bit: u8, bits: u8 },
    #[error("a point of {coordinates} coordinates does not fit digit width {bits}")]
    PointDimension { coordinates: usize, bits: u8 },
}

/// A chunk with more than one stored indicator cannot name a digit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("chunk {start} has multiple stored indicators")]
pub struct MultipleIndicators {
    pub start: u16,
}

/// A digit of width `bits` stores indicators for digits `1..2^bits` beginning
/// at `start`; digit zero is represented by their complemented parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    start: u16,
    bits: u8,
}

impl Chunk {
    /// Checks `1 <= bits <= 6` and that all indicators lie in one sheet.
    pub const fn new(start: u16, bits: u8) -> Result<Self, ChunkError> {
        if bits == 0 || bits as usize > MAX_EXECUTION_CHUNK_BITS {
            return Err(ChunkError::WidthOutOfRange { bits });
        }
        if start as usize % SHEET_COLUMNS + ((1_usize << bits) - 1) > SHEET_COLUMNS {
            return Err(ChunkError::ColumnRangeOutOfRange { start, bits });
        }
        Ok(Self::constant(start, bits))
    }
    pub(crate) const fn constant(start: u16, bits: u8) -> Self {
        Self { start, bits }
    }

    /// First stored indicator's column.
    #[inline]
    pub const fn start(self) -> u16 {
        self.start
    }

    /// Digit width in `1..=6`.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    pub const fn needs_mirror(self) -> bool {
        DigitZero::Affine.needs_mirror(self.bits())
    }

    /// Number of stored indicators, `2^bits - 1`.
    #[inline]
    pub const fn indicators(self) -> usize {
        (1_usize << self.bits) - 1
    }

    #[inline]
    fn mask(self, i: u8) -> u64 {
        const MASKS: [u64; 6] = [
            0x5555_5555_5555_5555,
            0x6666_6666_6666_6666,
            0x7878_7878_7878_7878,
            0x7f80_7f80_7f80_7f80,
            0x7fff_8000_7fff_8000,
            0x7fff_ffff_8000_0000,
        ];
        MASKS.get(usize::from(i)).copied().unwrap_or(0) & ((1_u64 << self.indicators()) - 1)
    }

    /// Bit `k-1` is set exactly when nonzero digit `k` has digit bit `i` set.
    #[inline]
    pub fn digit_bit_mask(self, i: u8) -> Result<u64, ChunkError> {
        if i >= self.bits {
            return Err(ChunkError::DigitBitOutOfRange {
                bit: i,
                bits: self.bits,
            });
        }
        Ok(self.mask(i))
    }

    /// Stored indicator `k` appears at bit `k-1` of the result.
    /// `row` is the sheet containing this chunk.
    #[inline]
    pub fn stored(self, row: &BitsRow) -> u64 {
        let start = usize::from(self.start) % SHEET_COLUMNS;
        let offset = start % 64;
        let low = row.get(start / 64).copied().unwrap_or(0) >> offset;
        let high = if offset + self.indicators() > 64 {
            row.get(start / 64 + 1).copied().unwrap_or(0) << (64 - offset)
        } else {
            0
        };
        (low | high) & ((1_u64 << self.indicators()) - 1)
    }

    /// Returns the digit for zero or one stored indicator; rejects multiple indicators.
    #[inline]
    pub fn checked_digit(self, row: &BitsRow) -> Result<u8, MultipleIndicators> {
        let stored = self.stored(row);
        if stored & stored.wrapping_sub(1) != 0 {
            return Err(MultipleIndicators { start: self.start });
        }
        Ok(stored.bit_width() as u8)
    }

    /// All indicators, `(stored << 1) | (1 XOR parity(stored))`.
    #[inline]
    pub fn full(self, row: &BitsRow) -> u64 {
        let stored = self.stored(row);
        (stored << 1) | u64::from(1 ^ (stored.count_ones() & 1))
    }

    /// Linear digit bit `parity(stored AND digit_bit_mask(i))`.
    #[inline]
    pub fn digit_bit(self, row: &BitsRow, i: u8) -> Result<bool, ChunkError> {
        Ok((self.stored(row) & self.digit_bit_mask(i)?).count_ones() & 1 != 0)
    }

    /// Clears this chunk in its sheet row and writes the indicator for `digit` (none for zero).
    /// An out-of-range digit leaves the row unchanged.
    #[inline]
    pub fn write_digit(self, row: &mut BitsRow, digit: u8) -> Result<(), ChunkError> {
        if usize::from(digit) > self.indicators() {
            return Err(ChunkError::DigitOutOfRange {
                digit,
                bits: self.bits,
            });
        }
        self.write_validated_digit(row, digit);
        Ok(())
    }

    #[inline]
    fn write_validated_digit(self, row: &mut BitsRow, digit: u8) {
        let start = usize::from(self.start) % SHEET_COLUMNS;
        let offset = start % 64;
        let mask = (1_u64 << self.indicators()) - 1;
        let hot = if digit == 0 { 0 } else { 1_u64 << (digit - 1) };
        if let Some(word) = row.get_mut(start / 64) {
            *word = (*word & !(mask << offset)) | (hot << offset);
        }
        if offset + self.indicators() > 64 {
            if let Some(word) = row.get_mut(start / 64 + 1) {
                *word = (*word & !(mask >> (64 - offset))) | (hot >> (64 - offset));
            }
        }
    }
}

#[inline]
pub(crate) fn bit(row: &BitsRow, column: usize) -> bool {
    row.get(column / 64)
        .is_some_and(|word| word & (1_u64 << (column % 64)) != 0)
}

#[inline]
pub(crate) fn set_bit(row: &mut BitsRow, column: usize, value: bool) {
    if let Some(word) = row.get_mut(column / 64) {
        let mask = 1_u64 << (column % 64);
        *word = (*word & !mask) | (u64::from(value) << (column % 64));
    }
}

/// A violated size, RAM placement, or committed index bound.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LayoutError {
    #[error("{name} exponent {log_size} is outside its permitted range")]
    LogSizeOutOfRange { name: &'static str, log_size: usize },
    #[error("lowest address {lowest_address} is not a multiple of 8")]
    LowestAddressNotAligned { lowest_address: u64 },
    #[error("RAM at lowest address {lowest_address} with exponent {log_K_ram} exceeds 2^64")]
    RamRangeOverflow {
        lowest_address: u64,
        log_K_ram: usize,
    },
    #[error("committed row needs {used_columns} columns, exceeding 256")]
    BitsRowOverflow { used_columns: usize },
    #[error("{name} index {index} does not fit exponent {log_size}")]
    IndexOutOfRange {
        name: &'static str,
        index: u64,
        log_size: usize,
    },
    #[error("RAM exponent {log_K_ram} exceeds 32")]
    RamExponentTooLarge { log_K_ram: usize },
    #[error(
        "no read-address chunk counts fit one sheet at exponents ({log_K_bytecode}, {log_K_ram})"
    )]
    NoChunkLayout {
        log_K_bytecode: usize,
        log_K_ram: usize,
    },
}

/// Occupied committed columns from 66, excluding sheet-padding gaps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectColumns {
    first: Range<usize>,
    second: Range<usize>,
}

impl DirectColumns {
    /// Whether a column is occupied by a direct matrix input.
    #[inline]
    pub fn contains(&self, column: &usize) -> bool {
        self.first.contains(column) || self.second.contains(column)
    }

    /// Occupied columns in increasing order, skipping any gap.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.first.clone().chain(self.second.clone())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BytecodeSheet {
    chunks: Range<usize>,
    bit_offset: usize,
}

/// Column ownership: `Inc`, `ShouldBranch`, `JalrLowBit`, two 3-bit `Pos`
/// chunks, `KeysDiffer`, RAM chunks, bytecode chunks, then spare columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    configuration: Configuration,
    log_K_bytecode: usize,
    log_K_ram: usize,
    lowest_address: u64,
    bytecode_ra: Vec<Chunk>,
    bytecode_sheets: [BytecodeSheet; 1 << MAX_LOG_SHEETS],
    ram_ra: Vec<Chunk>,
    pos_ra: [Chunk; 2],
    used_columns: usize,
    log_sheets: usize,
    gap: Option<Range<usize>>,
}

#[derive(Clone, Copy)]
pub(crate) struct AddressIndexWriter<'a> {
    chunks: &'a [Chunk],
    bit_offset: usize,
    log_size: usize,
    name: &'static str,
}

impl AddressIndexWriter<'_> {
    #[inline]
    pub(crate) fn write(&self, row: &mut BitsRow, index: u64) -> Result<(), LayoutError> {
        Layout::write_index(
            self.chunks,
            row,
            index,
            self.name,
            self.log_size,
            self.bit_offset,
        )
    }
}

impl Layout {
    /// The low and high Pos chunks, the same in every layout.
    pub const POS_RA: [Chunk; 2] = [Chunk::constant(66, 3), Chunk::constant(73, 3)];

    /// Checks address exponents, alignment, the non-wrapping RAM range and
    /// the supported sheet cap [`MAX_LOG_SHEETS`].
    pub fn new(
        log_K_bytecode: usize,
        log_K_ram: usize,
        lowest_address: u64,
    ) -> Result<Self, LayoutError> {
        Self::new_with_configuration(
            log_K_bytecode,
            log_K_ram,
            lowest_address,
            Configuration::RV64I,
        )
    }

    /// Places the committed columns for the selected ISA. Statement domain checks
    /// remain the responsibility of preprocessing.
    pub fn new_with_configuration(
        log_K_bytecode: usize,
        log_K_ram: usize,
        lowest_address: u64,
        configuration: Configuration,
    ) -> Result<Self, LayoutError> {
        Self::check_domain(log_K_bytecode, log_K_ram, lowest_address, configuration)?;
        let (d_bytecode, d_ram) =
            chunk_counts(log_K_bytecode, log_K_ram).ok_or(LayoutError::NoChunkLayout {
                log_K_bytecode,
                log_K_ram,
            })?;
        Self::from_widths(
            log_K_bytecode,
            log_K_ram,
            lowest_address,
            configuration,
            &balanced_widths(log_K_bytecode, d_bytecode).unwrap_or_default(),
            &balanced_widths(log_K_ram, d_ram).unwrap_or_default(),
        )
    }

    fn check_domain(
        log_K_bytecode: usize,
        log_K_ram: usize,
        lowest_address: u64,
        configuration: Configuration,
    ) -> Result<(), LayoutError> {
        if log_K_bytecode == 0 || log_K_bytecode > configuration.max_log_bytecode() {
            return Err(LayoutError::LogSizeOutOfRange {
                name: "log_K_bytecode",
                log_size: log_K_bytecode,
            });
        }
        if log_K_ram == 0 {
            return Err(LayoutError::LogSizeOutOfRange {
                name: "log_K_ram",
                log_size: log_K_ram,
            });
        }
        if log_K_ram > MAX_LOG_K_RAM {
            return Err(LayoutError::RamExponentTooLarge { log_K_ram });
        }
        if !lowest_address.is_multiple_of(WORD_BYTES) {
            return Err(LayoutError::LowestAddressNotAligned { lowest_address });
        }
        if u128::from(lowest_address) + (u128::from(WORD_BYTES) << log_K_ram) > 1_u128 << 64 {
            return Err(LayoutError::RamRangeOverflow {
                lowest_address,
                log_K_ram,
            });
        }
        Ok(())
    }

    /// A family-aware candidate. Admission uses the native constructor first;
    /// this chooses balanced read-address chunks with at most six bits each.
    pub fn with_read_address_counts(
        &self,
        bytecode: usize,
        ram: usize,
    ) -> Result<Self, LayoutError> {
        let widths = |bits: usize, count: usize| -> Result<Vec<u8>, LayoutError> {
            if count == 0
                || count > bits
                || count > MAX_CHUNKS
                || bits > count * MAX_EXECUTION_CHUNK_BITS
            {
                return Err(LayoutError::LogSizeOutOfRange {
                    name: "read_address_chunks",
                    log_size: count,
                });
            }
            Ok(balanced_widths(bits, count).unwrap_or_default())
        };
        Self::from_widths(
            self.log_K_bytecode,
            self.log_K_ram,
            self.lowest_address,
            self.configuration,
            &widths(self.log_K_bytecode, bytecode)?,
            &widths(self.log_K_ram, ram)?,
        )
    }

    /// Materializes the read-address widths selected by trusted admission.
    pub fn from_admitted_widths(
        log_K_bytecode: usize,
        log_K_ram: usize,
        lowest_address: u64,
        configuration: Configuration,
        bytecode: &[u8],
        ram: &[u8],
    ) -> Result<Self, LayoutError> {
        Self::check_domain(log_K_bytecode, log_K_ram, lowest_address, configuration)?;
        Self::from_widths(
            log_K_bytecode,
            log_K_ram,
            lowest_address,
            configuration,
            bytecode,
            ram,
        )
    }

    pub(crate) fn from_widths(
        log_K_bytecode: usize,
        log_K_ram: usize,
        lowest_address: u64,
        configuration: Configuration,
        bytecode: &[u8],
        ram: &[u8],
    ) -> Result<Self, LayoutError> {
        for (bits, widths) in [(log_K_bytecode, bytecode), (log_K_ram, ram)] {
            if widths.is_empty() || widths.len() > MAX_CHUNKS || widths.len() > bits {
                return Err(LayoutError::LogSizeOutOfRange {
                    name: "read_address_chunks",
                    log_size: widths.len(),
                });
            }
            if let Some(&width) = widths
                .iter()
                .find(|&&width| !(1..=MAX_EXECUTION_CHUNK_BITS as u8).contains(&width))
            {
                return Err(LayoutError::LogSizeOutOfRange {
                    name: "read_address_chunk_bits",
                    log_size: usize::from(width),
                });
            }
            let total = widths.iter().map(|&width| usize::from(width)).sum();
            if total != bits {
                return Err(LayoutError::LogSizeOutOfRange {
                    name: "read_address_bits",
                    log_size: total,
                });
            }
        }
        let unpadded_columns = FIXED_COLUMNS + width_columns(bytecode) + width_columns(ram);
        let mut start = FIXED_COLUMNS as u16;
        let mut gap = None;
        let ram_ra = Self::address_chunks(ram, &mut start, &mut gap);
        let bytecode_ra = Self::address_chunks(bytecode, &mut start, &mut gap);
        let used_columns = usize::from(start);
        let log_sheets = used_columns
            .div_ceil(SHEET_COLUMNS)
            .next_power_of_two()
            .ilog2() as usize;
        if log_sheets > MAX_LOG_SHEETS {
            return Err(LayoutError::BitsRowOverflow {
                used_columns: unpadded_columns,
            });
        }
        let mut chunk_start = 0;
        let mut bit_offset = 0;
        let bytecode_sheets = std::array::from_fn(|sheet| {
            let chunk_end = bytecode_ra
                .partition_point(|chunk| usize::from(chunk.start()) / SHEET_COLUMNS <= sheet);
            let placement = BytecodeSheet {
                chunks: chunk_start..chunk_end,
                bit_offset,
            };
            bit_offset += bytecode_ra
                .iter()
                .take(chunk_end)
                .skip(chunk_start)
                .map(|chunk| usize::from(chunk.bits()))
                .sum::<usize>();
            chunk_start = chunk_end;
            placement
        });
        let pos_ra = Self::POS_RA;
        Ok(Self {
            configuration,
            log_K_bytecode,
            log_K_ram,
            lowest_address,
            bytecode_ra,
            bytecode_sheets,
            ram_ra,
            pos_ra,
            used_columns,
            log_sheets,
            gap,
        })
    }

    fn address_chunks(
        widths: &[u8],
        start: &mut u16,
        gap: &mut Option<Range<usize>>,
    ) -> Vec<Chunk> {
        let mut out = Vec::with_capacity(widths.len());
        for &bits in widths {
            let indicators = (1_u16 << bits) - 1;
            if usize::from(*start) % SHEET_COLUMNS + usize::from(indicators) > SHEET_COLUMNS {
                let next = usize::from(*start).next_multiple_of(SHEET_COLUMNS);
                *gap = Some(usize::from(*start)..next);
                *start = next as u16;
            }
            out.push(Chunk::constant(*start, bits));
            *start += indicators;
        }
        out
    }

    #[cfg(test)]
    fn new_without_ram_range_check(
        log_K_bytecode: usize,
        log_K_ram: usize,
        lowest_address: u64,
    ) -> Result<Self, LayoutError> {
        let mut layout = Self::new(log_K_bytecode, log_K_ram, 0)?;
        if !lowest_address.is_multiple_of(WORD_BYTES) {
            return Err(LayoutError::LowestAddressNotAligned { lowest_address });
        }
        layout.lowest_address = lowest_address;
        Ok(layout)
    }

    /// ISA rules used by the decode and router layers.
    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    /// Bytecode address exponent.
    #[inline]
    pub fn log_K_bytecode(&self) -> usize {
        self.log_K_bytecode
    }

    /// RAM word address exponent.
    #[inline]
    pub fn log_K_ram(&self) -> usize {
        self.log_K_ram
    }

    /// Base address subtracted from memory displacements.
    #[inline]
    pub fn lowest_address(&self) -> u64 {
        self.lowest_address
    }

    /// Bytecode address chunks in least-significant order.
    #[inline]
    pub fn bytecode_ra(&self) -> &[Chunk] {
        &self.bytecode_ra
    }

    /// RAM word address chunks in least-significant order.
    #[inline]
    pub fn ram_ra(&self) -> &[Chunk] {
        &self.ram_ra
    }

    /// Low and high 3-bit `Pos` chunks.
    #[inline]
    pub fn pos_ra(&self) -> [Chunk; 2] {
        self.pos_ra
    }

    /// Chunks in constraint order: bytecode, RAM, low Pos, high Pos.
    #[inline]
    pub fn chunks(&self) -> impl Iterator<Item = Chunk> + '_ {
        self.bytecode_ra
            .iter()
            .chain(&self.ram_ra)
            .chain(&self.pos_ra)
            .copied()
    }

    /// Certified chunks with their bit offsets in the concatenated bytecode, RAM and Pos indices.
    pub fn certified_chunks(&self) -> impl Iterator<Item = (usize, Chunk)> + '_ {
        let mut offset = 0;
        self.chunks().filter_map(move |chunk| {
            let start = offset;
            offset += usize::from(chunk.bits());
            chunk.needs_mirror().then_some((start, chunk))
        })
    }

    /// Rejects chunks with more than one stored indicator.
    pub fn check_one_hot(&self, bits: &BitsRow) -> Result<(), MultipleIndicators> {
        for chunk in self.chunks() {
            let _ = chunk.checked_digit(bits)?;
        }
        Ok(())
    }

    /// `KeysDiffer` column.
    #[inline]
    pub fn keys_differ(&self) -> usize {
        80
    }

    /// `ShouldBranch` column.
    #[inline]
    pub fn should_branch(&self) -> usize {
        64
    }

    /// `JalrLowBit` column.
    #[inline]
    pub fn jalr_low_bit(&self) -> usize {
        65
    }

    /// Occupied committed columns read directly by the R1CS matrices.
    /// Excludes `Inc`, `ShouldBranch` and `JalrLowBit`.
    #[inline]
    pub fn direct_columns(&self) -> DirectColumns {
        let (first_end, second) = match &self.gap {
            Some(gap) => (gap.start, gap.end..self.used_columns),
            None => (self.used_columns, 0..0),
        };
        DirectColumns {
            first: usize::from(self.pos_ra[0].start())..first_end,
            second,
        }
    }

    /// Exponent of the number of sheets in the minimal placement.
    #[inline]
    pub fn log_sheets(&self) -> usize {
        self.log_sheets
    }

    /// Committed columns per cycle, including gaps and spare columns.
    #[inline]
    pub fn columns(&self) -> usize {
        SHEET_COLUMNS << self.log_sheets
    }

    /// First committed column of the device inner fold output.
    pub const INNER_BITS_START: usize = 768;

    /// Power-of-two witness width containing the virtual words and committed bits.
    #[inline]
    pub fn witness_columns(&self) -> usize {
        (Self::INNER_BITS_START + self.columns()).next_power_of_two()
    }

    /// Committed sources of the Variant router: flags, position and RAM indicators.
    /// Excludes bytecode indicators, which have no routes.
    #[inline]
    pub fn variant_columns(&self) -> Range<usize> {
        let end = self.ram_ra.last().map_or(self.keys_differ() + 1, |chunk| {
            usize::from(chunk.start()) + chunk.indicators()
        });
        self.should_branch()..end
    }

    /// End of the last occupied column, including sheet-padding gaps.
    #[inline]
    pub fn used_columns(&self) -> usize {
        self.used_columns
    }

    /// Increment word at columns `0..64`.
    #[inline]
    pub fn inc(&self, row: &BitsRow) -> u64 {
        let [inc, ..] = *row;
        inc
    }

    #[inline]
    fn index(chunks: &[Chunk], row: &BitsRow) -> u64 {
        let mut out = 0;
        let mut from = 0;
        for chunk in chunks {
            let stored = chunk.stored(row);
            for i in 0..chunk.bits {
                out |= u64::from((stored & chunk.mask(i)).count_ones() & 1 != 0)
                    << (from + usize::from(i));
            }
            from += usize::from(chunk.bits);
        }
        out
    }

    /// Bytecode index reconstructed linearly from digit indicator parities.
    #[inline]
    pub fn bytecode_index(&self, row: &BitsRow) -> u64 {
        Self::index(&self.bytecode_ra, row)
    }

    /// RAM word index reconstructed linearly from digit indicator parities.
    #[inline]
    pub fn ram_index(&self, row: &BitsRow) -> u64 {
        Self::index(&self.ram_ra, row)
    }

    /// Six-bit position reconstructed linearly from the two Pos chunks.
    #[inline]
    pub fn pos(&self, row: &BitsRow) -> u8 {
        Self::index(&self.pos_ra, row) as u8
    }

    #[inline]
    fn write_index(
        chunks: &[Chunk],
        row: &mut BitsRow,
        index: u64,
        name: &'static str,
        log_size: usize,
        bit_offset: usize,
    ) -> Result<(), LayoutError> {
        if index >= 1_u64 << log_size {
            return Err(LayoutError::IndexOutOfRange {
                name,
                index,
                log_size,
            });
        }
        let mut remaining = index >> bit_offset;
        for chunk in chunks {
            let digit = (remaining & chunk.indicators() as u64) as u8;
            chunk.write_validated_digit(row, digit);
            remaining >>= chunk.bits;
        }
        Ok(())
    }

    /// Clears and writes bytecode chunks; rejects an index outside `2^log_K_bytecode`.
    #[inline]
    pub fn write_bytecode_index(&self, row: &mut BitsRow, index: u64) -> Result<(), LayoutError> {
        self.write_bytecode_index_in_sheet(row, index, 0)
    }

    /// Writes only the bytecode chunks in `sheet`, using absolute chunk placement; rejects a sheet outside `2^log_sheets`.
    #[inline]
    pub fn write_bytecode_index_in_sheet(
        &self,
        row: &mut BitsRow,
        index: u64,
        sheet: usize,
    ) -> Result<(), LayoutError> {
        if sheet >= 1 << self.log_sheets {
            return Err(LayoutError::IndexOutOfRange {
                name: "sheet",
                index: sheet as u64,
                log_size: self.log_sheets,
            });
        }
        self.bytecode_index_writer(sheet).write(row, index)
    }

    pub(crate) fn bytecode_index_writer(&self, sheet: usize) -> AddressIndexWriter<'_> {
        #[expect(
            clippy::indexing_slicing,
            reason = "Layout::new caches valid ranges into its private bytecode_ra vector"
        )]
        let (chunks, bit_offset) = if self.log_sheets == 0 && sheet == 0 {
            (self.bytecode_ra.as_slice(), 0)
        } else if let Some(placement) = self.bytecode_sheets.get(sheet) {
            (
                &self.bytecode_ra[placement.chunks.clone()],
                placement.bit_offset,
            )
        } else {
            (&[][..], 0)
        };
        AddressIndexWriter {
            chunks,
            bit_offset,
            log_size: self.log_K_bytecode,
            name: "bytecode",
        }
    }

    pub(crate) fn ram_index_writer(&self, sheet: usize) -> AddressIndexWriter<'_> {
        let first = self
            .ram_ra
            .partition_point(|chunk| usize::from(chunk.start()) / SHEET_COLUMNS < sheet);
        let end = self
            .ram_ra
            .partition_point(|chunk| usize::from(chunk.start()) / SHEET_COLUMNS <= sheet);
        let bit_offset = self
            .ram_ra
            .iter()
            .take(first)
            .map(|chunk| usize::from(chunk.bits()))
            .sum();
        AddressIndexWriter {
            chunks: self.ram_ra.get(first..end).unwrap_or_default(),
            bit_offset,
            log_size: self.log_K_ram,
            name: "RAM",
        }
    }

    /// Clears and writes RAM chunks; rejects an index outside `2^log_K_ram`.
    #[inline]
    pub fn write_ram_index(&self, row: &mut BitsRow, index: u64) -> Result<(), LayoutError> {
        self.write_ram_index_in_sheet(row, index, 0)
    }

    /// Write only the RAM chunks in one admitted native sheet.
    pub fn write_ram_index_in_sheet(
        &self,
        row: &mut BitsRow,
        index: u64,
        sheet: usize,
    ) -> Result<(), LayoutError> {
        if sheet >= 1 << self.log_sheets {
            return Err(LayoutError::IndexOutOfRange {
                name: "sheet",
                index: sheet as u64,
                log_size: self.log_sheets,
            });
        }
        self.ram_index_writer(sheet).write(row, index)
    }

    /// Clears and writes Pos chunks; rejects a position outside `0..64`.
    #[inline]
    pub fn write_pos(&self, row: &mut BitsRow, pos: u8) -> Result<(), LayoutError> {
        Self::write_index(&self.pos_ra, row, u64::from(pos), "Pos", 6, 0)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "test fixtures use checked valid descriptors"
)]
mod tests;
