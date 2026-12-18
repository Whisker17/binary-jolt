use super::{encode_digit, CycleSource, PreparedGroups, SourceError};
use std::ops::Range;

pub(super) const ROW_CHUNK: usize = 4096;
pub(super) const MAX_COLUMNS: usize = 128;
const TILE_ENTRIES: usize = 4096;

#[derive(Clone, Copy)]
pub(super) enum GroupColumns<'a> {
    RunFive(usize),
    Eight([usize; 8]),
    General(&'a [usize]),
}

impl<'a> GroupColumns<'a> {
    #[expect(
        clippy::expect_used,
        reason = "the matching length fixes the array width"
    )]
    pub(super) fn new(columns: &'a [usize]) -> Self {
        match columns.len() {
            5 if columns.windows(2).all(|pair| pair[0] + 1 == pair[1]) => Self::RunFive(columns[0]),
            8 => Self::Eight(columns.try_into().expect("eight columns")),
            _ => Self::General(columns),
        }
    }
}

pub(super) struct GroupChunk<'a> {
    pub(super) bytes: &'a mut [u8],
    pub(super) columns: &'a GroupColumns<'a>,
    pub(super) bias: u16,
}

#[inline]
fn group_byte(value: u16, bias: u16) -> u8 {
    value.wrapping_sub(bias) as u8
}

#[expect(
    clippy::expect_used,
    reason = "the validated run and fixed width establish the slice extent"
)]
fn narrow_run<const N: usize>(digits: &[u16], start: usize, bias: u16) -> [u8; N] {
    let values: &[u16; N] = digits[start..start + N].try_into().expect("compiled run");
    values.map(|value| group_byte(value, bias))
}

fn gather_group<const N: usize>(digits: &[u16], indices: [usize; N], bias: u16) -> [u8; N] {
    indices.map(|column| group_byte(digits[column], bias))
}

impl GroupChunk<'_> {
    fn write_cycle(&mut self, digits: &[u16], offset: usize) {
        match *self.columns {
            GroupColumns::RunFive(start) => {
                self.bytes.as_chunks_mut::<5>().0[offset] = narrow_run(digits, start, self.bias);
            }
            GroupColumns::Eight(indices) => {
                self.bytes.as_chunks_mut::<8>().0[offset] =
                    gather_group(digits, indices, self.bias);
            }
            GroupColumns::General(columns) => {
                let width = columns.len();
                for (slot, &column) in self.bytes[offset * width..(offset + 1) * width]
                    .iter_mut()
                    .zip(columns)
                {
                    *slot = group_byte(digits[column], self.bias);
                }
            }
        }
    }
}

pub(super) struct RowColumn {
    pub(super) column: usize,
    pub(super) bound: usize,
}

trait Outputs {
    fn check(&self, columns: usize, cycles: usize);
    fn write(&mut self, digits: &[u16], offset: usize);
}

/// The witness memory walk's outputs.
pub(super) struct WitnessOutputs<'a> {
    bytecode: &'a mut [[u8; 5]],
    ram: &'a mut [[u8; 5]],
    pos: &'a mut [[u8; 2]],
    registers: &'a mut [[u8; 3]],
    router: &'a mut [[u8; 8]],
    store: &'a mut [u8],
    keys_differ: &'a mut [u8],
}

impl<'a> WitnessOutputs<'a> {
    const COLUMN_COUNT: usize = 24;
    const BYTECODE_COLUMN: usize = 0;
    const RAM_COLUMN: usize = 5;
    const POSITION_COLUMN: usize = 10;
    const VARIANT_COLUMN: usize = 12;
    const KEY_COLUMN: usize = 17;
    const REGISTER_COLUMN: usize = 20;
    const STORE_COLUMN: usize = 23;
    const ROUTER_COLUMNS: [usize; 8] = [
        Self::VARIANT_COLUMN,
        Self::POSITION_COLUMN,
        Self::POSITION_COLUMN + 1,
        13,
        14,
        15,
        16,
        18,
    ];

    pub(super) fn select(
        columns: usize,
        row_columns: &[RowColumn],
        groups: &PreparedGroups,
    ) -> bool {
        columns == Self::COLUMN_COUNT
            && row_columns.iter().map(|column| column.column).eq([
                Self::VARIANT_COLUMN,
                Self::REGISTER_COLUMN,
                Self::REGISTER_COLUMN + 1,
                Self::REGISTER_COLUMN + 2,
            ])
            && Self::matches(groups)
    }

    fn matches(groups: &PreparedGroups) -> bool {
        let [bytecode, ram, pos, registers] = groups.present.as_slice() else {
            return false;
        };
        let [router, store, keys_differ] = groups.optional.as_slice() else {
            return false;
        };
        bytecode
            .columns()
            .iter()
            .copied()
            .eq(Self::BYTECODE_COLUMN..Self::BYTECODE_COLUMN + 5)
            && ram
                .columns()
                .iter()
                .copied()
                .eq(Self::RAM_COLUMN..Self::RAM_COLUMN + 5)
            && pos
                .columns()
                .iter()
                .copied()
                .eq(Self::POSITION_COLUMN..Self::POSITION_COLUMN + 2)
            && registers
                .columns()
                .iter()
                .copied()
                .eq(Self::REGISTER_COLUMN..Self::REGISTER_COLUMN + 3)
            && router.columns() == Self::ROUTER_COLUMNS
            && store.columns() == [Self::STORE_COLUMN]
            && keys_differ.columns() == [Self::KEY_COLUMN]
    }

    fn new(output: &'a mut [Option<GroupChunk<'_>>], offset: usize, cycles: usize) -> Option<Self> {
        let [Some(bytecode), Some(ram), Some(pos), Some(registers), Some(router), Some(store), Some(keys_differ)] =
            output
        else {
            return None;
        };
        let range = offset..offset + cycles;
        Some(Self {
            bytecode: &mut bytecode.bytes.as_chunks_mut::<5>().0[range.clone()],
            ram: &mut ram.bytes.as_chunks_mut::<5>().0[range.clone()],
            pos: &mut pos.bytes.as_chunks_mut::<2>().0[range.clone()],
            registers: &mut registers.bytes.as_chunks_mut::<3>().0[range.clone()],
            router: &mut router.bytes.as_chunks_mut::<8>().0[range.clone()],
            store: &mut store.bytes[range.clone()],
            keys_differ: &mut keys_differ.bytes[range],
        })
    }
}

impl Outputs for WitnessOutputs<'_> {
    #[inline(always)]
    fn check(&self, columns: usize, cycles: usize) {
        assert_eq!(columns, Self::COLUMN_COUNT);
        assert!(
            self.bytecode.len() >= cycles
                && self.ram.len() >= cycles
                && self.pos.len() >= cycles
                && self.registers.len() >= cycles
                && self.router.len() >= cycles
                && self.store.len() >= cycles
                && self.keys_differ.len() >= cycles
        );
    }
    #[inline(always)]
    fn write(&mut self, digits: &[u16], offset: usize) {
        self.bytecode[offset] = narrow_run(digits, Self::BYTECODE_COLUMN, 1);
        self.ram[offset] = narrow_run(digits, Self::RAM_COLUMN, 1);
        self.pos[offset] = narrow_run(digits, Self::POSITION_COLUMN, 1);
        self.registers[offset] = narrow_run(digits, Self::REGISTER_COLUMN, 1);
        self.router[offset] = [
            group_byte(digits[Self::ROUTER_COLUMNS[0]], 0),
            group_byte(digits[Self::ROUTER_COLUMNS[1]], 0),
            group_byte(digits[Self::ROUTER_COLUMNS[2]], 0),
            group_byte(digits[Self::ROUTER_COLUMNS[3]], 0),
            group_byte(digits[Self::ROUTER_COLUMNS[4]], 0),
            group_byte(digits[Self::ROUTER_COLUMNS[5]], 0),
            group_byte(digits[Self::ROUTER_COLUMNS[6]], 0),
            group_byte(digits[Self::ROUTER_COLUMNS[7]], 0),
        ];
        self.store[offset] = group_byte(digits[Self::STORE_COLUMN], 0);
        self.keys_differ[offset] = group_byte(digits[Self::KEY_COLUMN], 0);
    }
}

struct WitnessRows;
impl RowChecker for WitnessRows {
    fn check(&self, columns: usize, rows: usize, cache: &[u16]) {
        assert_eq!(columns, WitnessOutputs::COLUMN_COUNT);
        assert!(cache.as_chunks::<4>().0.len() >= rows);
    }
    #[inline(always)]
    fn compare(&self, row: usize, digits: &[u16], cache: &[u16]) -> bool {
        let expected = &cache.as_chunks::<4>().0[row];
        let first = WitnessOutputs::REGISTER_COLUMN;
        let registers = digits[first..first + 3].iter().zip(&expected[1..]).fold(
            digits[WitnessOutputs::VARIANT_COLUMN] ^ expected[0],
            |bad, (a, b)| bad | (a ^ b),
        );
        registers != 0
    }
}

struct GeneralOutputs<'a, 'b> {
    groups: &'a mut [Option<GroupChunk<'b>>],
    offset: usize,
}
impl Outputs for GeneralOutputs<'_, '_> {
    fn check(&self, _: usize, _: usize) {}
    fn write(&mut self, digits: &[u16], offset: usize) {
        for group in self.groups.iter_mut().flatten() {
            group.write_cycle(digits, self.offset + offset);
        }
    }
}

trait RowChecker {
    fn check(&self, columns: usize, rows: usize, cache: &[u16]);
    fn compare(&self, row: usize, digits: &[u16], cache: &[u16]) -> bool;
}

struct GeneralRows<'a> {
    columns: &'a [RowColumn],
}
impl RowChecker for GeneralRows<'_> {
    fn check(&self, _: usize, _: usize, _: &[u16]) {}
    fn compare(&self, row: usize, digits: &[u16], cache: &[u16]) -> bool {
        let width = self.columns.len();
        let expected = &cache[row * width..(row + 1) * width];
        self.columns
            .iter()
            .zip(expected)
            .fold(0_u16, |bad, (column, &value)| {
                bad | (digits[column.column] ^ value)
            })
            != 0
    }
}

struct TilePass<'a> {
    start: usize,
    rows: usize,
    tile: &'a [u16],
    maxima: &'a mut [u16; MAX_COLUMNS],
    minima: &'a mut [u16; MAX_COLUMNS],
    rejected: &'a mut bool,
}

pub(super) struct CycleValidation<'a> {
    pub(super) bounds: &'a [u16],
    pub(super) present: &'a [u16],
    pub(super) row_columns: &'a [RowColumn],
    pub(super) witness_memory: bool,
    pub(super) row_cache: Option<&'a [u16]>,
}

impl CycleValidation<'_> {
    pub(super) fn validate_chunk(
        &self,
        source: &impl CycleSource,
        cycles: Range<usize>,
        rows: usize,
        output: &mut [Option<GroupChunk<'_>>],
    ) -> Result<(), SourceError> {
        let columns = self.bounds.len();
        let tile_cycles = TILE_ENTRIES / columns.max(1);
        let mut buffer = [0_u16; TILE_ENTRIES];
        for start in (cycles.start..cycles.end).step_by(tile_cycles) {
            let end = (start + tile_cycles).min(cycles.end);
            let tile = &mut buffer[..(end - start) * columns];
            source.digits(start..end, tile);
            if self.row_cache.is_none() && !self.row_columns.is_empty() {
                self.scalar_ladder(source, start..end, rows, tile)?;
                for (offset, digits) in tile.chunks_exact(columns).enumerate() {
                    for group in output.iter_mut().flatten() {
                        group.write_cycle(digits, start - cycles.start + offset);
                    }
                }
                continue;
            }
            let mut maxima = [0_u16; MAX_COLUMNS];
            let mut minima = [u16::MAX; MAX_COLUMNS];
            let mut rejected = false;
            if columns == 0 {
                rejected = (start..end).any(|cycle| source.bytecode_index(cycle) >= rows);
            } else {
                self.select_tile(
                    source,
                    TilePass {
                        start,
                        rows,
                        tile,
                        maxima: &mut maxima,
                        minima: &mut minima,
                        rejected: &mut rejected,
                    },
                    output,
                    start - cycles.start,
                );
            }
            rejected |= maxima[..columns]
                .iter()
                .zip(self.bounds)
                .any(|(&maximum, &bound)| maximum > bound);
            rejected |= minima[..columns]
                .iter()
                .zip(self.present)
                .any(|(&minimum, &present)| minimum < present);
            if rejected {
                self.scalar_ladder(source, start..end, rows, tile)?;
            }
        }
        Ok(())
    }

    fn select_tile<S: CycleSource>(
        &self,
        source: &S,
        pass: TilePass<'_>,
        output: &mut [Option<GroupChunk<'_>>],
        offset: usize,
    ) {
        if self.witness_memory {
            let cycles = pass.tile.len() / self.bounds.len();
            if let Some(outputs) = WitnessOutputs::new(output, offset, cycles) {
                return self.validate_accumulate(
                    source,
                    pass.start,
                    pass.rows,
                    pass.tile,
                    pass.maxima,
                    pass.minima,
                    pass.rejected,
                    outputs,
                    WitnessRows,
                );
            }
        }
        let source: &dyn CycleSource = source;
        self.validate_accumulate(
            source,
            pass.start,
            pass.rows,
            pass.tile,
            pass.maxima,
            pass.minima,
            pass.rejected,
            GeneralOutputs {
                groups: output,
                offset,
            },
            GeneralRows {
                columns: self.row_columns,
            },
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "separate slice references preserve noalias in the accumulator loop"
    )]
    fn validate_accumulate<O: Outputs, R: RowChecker, S: CycleSource + ?Sized>(
        &self,
        source: &S,
        start: usize,
        rows: usize,
        tile: &[u16],
        maxima: &mut [u16; MAX_COLUMNS],
        minima: &mut [u16; MAX_COLUMNS],
        rejected: &mut bool,
        mut output: O,
        checker: R,
    ) {
        let columns = self.bounds.len();
        let cycles = tile.len() / columns;
        output.check(columns, cycles);
        let cache = self.row_cache.unwrap_or_default();
        checker.check(columns, rows, cache);
        for (offset, digits) in (0..cycles).zip(tile.chunks_exact(columns)) {
            let row = source.bytecode_index(start + offset);
            if row >= rows {
                *rejected = true;
            } else {
                *rejected |= checker.compare(row, digits, cache);
            }
            for ((maximum, minimum), &value) in maxima[..columns]
                .iter_mut()
                .zip(&mut minima[..columns])
                .zip(digits)
            {
                *maximum = (*maximum).max(value);
                *minimum = (*minimum).min(value);
            }
            output.write(digits, offset);
        }
    }
    #[cold]
    #[inline(never)]
    fn scalar_ladder(
        &self,
        source: &impl CycleSource,
        cycles: Range<usize>,
        rows: usize,
        tile: &[u16],
    ) -> Result<(), SourceError> {
        for cycle in cycles.clone() {
            let row = source.bytecode_index(cycle);
            if row >= rows {
                return Err(SourceError::BytecodeIndex { cycle, row, rows });
            }
            for (column, &bound) in self.bounds.iter().enumerate() {
                let digit = source.digit(column, cycle);
                let encoded = tile[(cycle - cycles.start) * self.bounds.len() + column];
                if encoded != encode_digit(digit) {
                    return Err(SourceError::DigitView {
                        column,
                        cycle,
                        encoded,
                        digit,
                    });
                }
                if let Some(digit) = digit.filter(|&digit| digit >= usize::from(bound)) {
                    return Err(SourceError::Digit {
                        column,
                        cycle,
                        digit,
                        bound: usize::from(bound),
                    });
                }
                if source.by_row(column) {
                    let position = self.row_columns.iter().position(|row| row.column == column);
                    let cache_matches = position.is_none_or(|position| {
                        self.row_cache.is_none_or(|cache| {
                            cache[row * self.row_columns.len() + position] == encoded
                        })
                    });
                    if !cache_matches || digit != source.row_digit(column, row) {
                        return Err(SourceError::RowDigit { column, cycle, row });
                    }
                }
                if self.present[column] != 0 && digit.is_none() {
                    return Err(SourceError::MissingDigit { column, cycle });
                }
            }
        }
        // Every fast predicate forces a ladder fault on an immutable source:
        // bad index, encoded range/presence, or disagreement with the row cache.
        // A source that changes between reads violates the trait contract; this
        // total recheck does not introduce an impossible arm or an unsafe premise.
        Ok(())
    }
}
