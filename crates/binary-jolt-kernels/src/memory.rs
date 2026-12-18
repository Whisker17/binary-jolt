//! Memory views for the experiment in RV64I hash-based Jolt over binary fields.
//! Groups must belong to one prepared trace: construction checks their geometry,
//! but cannot check that association or the protocol meaning of a lifted word.

pub mod cycles;
pub(crate) mod pair;
pub mod ports;
pub use cycles::ReadCycles;
pub use ports::RamPortEvents;

use crate::packed::scatter::ScatterPlan;
use crate::par::{CycleChunks, ParError};
use crate::round::eq::eq_table;
use crate::source::{CycleSource, OptionalGroup, PresentGroup, ValidatedTrace};
use binary_jolt_arith::{BitLinearMap, Configuration};
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use rayon::prelude::*;
use std::sync::Arc;
use thiserror::Error;

/// Largest supported RAM address dimension.
pub const MAX_ADDRESS_BITS: usize = 32;

/// Malformed memory geometry or ownership, and the address capability bound.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum MemoryError {
    #[error("RAM address has {bits} bits; at least one is required")]
    AddressBits { bits: usize },
    #[error("RAM address has {bits} bits, supported maximum is {supported}")]
    UnsupportedAddressBits { bits: usize, supported: usize },
    #[error("register group has {columns} columns, expected three")]
    RegisterColumns { columns: usize },
    #[error("register column {column} has width {bits}, expected {expected}")]
    RegisterWidth {
        column: usize,
        bits: usize,
        expected: usize,
    },
    #[error("store group has {columns} columns, expected one")]
    StoreColumns { columns: usize },
    #[error("store column {column} has width {bits}, expected zero")]
    StoreWidth { column: usize, bits: usize },
    #[error("{group} group has {actual} cycles, expected {expected}")]
    Cycles {
        group: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("RAM group is still in use by {handles} other handles")]
    InUse { handles: usize },
    #[error("word {word} is outside {words} trace words")]
    Word { word: usize, words: usize },
    #[error("{words} words cannot be folded at {point} coordinates")]
    Words { words: usize, point: usize },
    #[error("point has {actual} coordinates, expected {expected}")]
    PointLength { expected: usize, actual: usize },
    #[error(transparent)]
    Geometry(#[from] ParError),
}

/// The groups retained independently by the value-evaluation core.
#[derive(Debug)]
pub(crate) struct RegisterStore {
    registers: PresentGroup,
    configuration: Configuration,
    store: OptionalGroup,
}

impl RegisterStore {
    pub(crate) fn configuration(&self) -> Configuration {
        self.configuration
    }
    pub(crate) fn cycles(&self) -> usize {
        self.registers.cycles()
    }
    #[inline]
    pub(crate) fn rd(&self, cycle: usize) -> usize {
        usize::from(self.registers.bytes()[3 * cycle + 2])
    }
    #[inline]
    pub(crate) fn registers(&self, cycle: usize) -> [usize; 3] {
        let bytes = &self.registers.bytes()[3 * cycle..3 * cycle + 3];
        [
            usize::from(bytes[0]),
            usize::from(bytes[1]),
            usize::from(bytes[2]),
        ]
    }
    #[inline]
    pub(crate) fn register_rows(
        &self,
        start: usize,
        len: usize,
    ) -> impl DoubleEndedIterator<Item = ([usize; 3], bool)> + ExactSizeIterator + '_ {
        let rows = self.registers.bytes().as_chunks::<3>().0;
        let mask = self.configuration.register_count() - 1;
        rows[start..start + len]
            .iter()
            .zip(&self.store.bytes()[start..start + len])
            .map(move |(&[a, b, c], &store)| {
                (
                    [
                        usize::from(a) & mask,
                        usize::from(b) & mask,
                        usize::from(c) & mask,
                    ],
                    store != 0,
                )
            })
    }
    #[inline]
    pub(crate) fn store(&self, cycle: usize) -> bool {
        self.store.bytes()[cycle] != 0
    }
}

/// Owned RAM, register and store byte groups, without a second digit gather.
/// Missing operands and accesses must already be present digits of value zero.
#[derive(Debug)]
pub struct MemoryTrace {
    ram: PresentGroup,
    pub(crate) register_store: Arc<RegisterStore>,
    address_bits: usize,
    encoding: AddressEncoding,
}

#[derive(Clone, Copy, Debug)]
enum AddressEncoding {
    FiveNibbles,
    General,
}

impl MemoryTrace {
    /// Checks column counts, widths and matching cycle counts without a cycle pass.
    pub fn new(
        configuration: Configuration,
        ram: PresentGroup,
        registers: PresentGroup,
        store: OptionalGroup,
    ) -> Result<Self, MemoryError> {
        let address_bits = ram.widths().iter().sum();
        if address_bits == 0 {
            return Err(MemoryError::AddressBits { bits: address_bits });
        }
        if address_bits > MAX_ADDRESS_BITS {
            return Err(MemoryError::UnsupportedAddressBits {
                bits: address_bits,
                supported: MAX_ADDRESS_BITS,
            });
        }
        if registers.columns().len() != 3 {
            return Err(MemoryError::RegisterColumns {
                columns: registers.columns().len(),
            });
        }
        for (operand, (&column, &bits)) in registers
            .columns()
            .iter()
            .zip(registers.widths())
            .enumerate()
        {
            let expected = if operand == 0 {
                Configuration::RV64I.log_register_count()
            } else {
                configuration.log_register_count()
            };
            if bits != expected {
                return Err(MemoryError::RegisterWidth {
                    column,
                    bits,
                    expected,
                });
            }
        }
        if store.columns().len() != 1 {
            return Err(MemoryError::StoreColumns {
                columns: store.columns().len(),
            });
        }
        if store.widths()[0] != 0 {
            return Err(MemoryError::StoreWidth {
                column: store.columns()[0],
                bits: store.widths()[0],
            });
        }
        for (group, actual) in [("registers", registers.cycles()), ("store", store.cycles())] {
            if actual != ram.cycles() {
                return Err(MemoryError::Cycles {
                    group,
                    expected: ram.cycles(),
                    actual,
                });
            }
        }
        let encoding = if ram.widths() == [4; 5] {
            AddressEncoding::FiveNibbles
        } else {
            AddressEncoding::General
        };
        Ok(Self {
            ram,
            register_store: Arc::new(RegisterStore {
                registers,
                configuration,
                store,
            }),
            address_bits,
            encoding,
        })
    }

    pub fn configuration(&self) -> Configuration {
        self.register_store.configuration()
    }

    pub fn cycles(&self) -> usize {
        self.ram.cycles()
    }
    pub fn address_bits(&self) -> usize {
        self.address_bits
    }

    /// Moves the original RAM allocation out if no other trace handle exists.
    /// Separate register/store handles may remain alive.
    pub fn into_ram_chunks(this: Arc<Self>) -> Result<PresentGroup, MemoryError> {
        Arc::try_unwrap(this)
            .map(|memory| memory.ram)
            .map_err(|memory| MemoryError::InUse {
                handles: Arc::strong_count(&memory) - 1,
            })
    }

    /// The caller reads only cycles below `cycles()`.
    #[inline]
    pub(crate) fn index(&self, cycle: usize) -> usize {
        if matches!(self.encoding, AddressEncoding::FiveNibbles) {
            let bytes = &self.ram.bytes()[5 * cycle..5 * cycle + 5];
            let packed = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            // ValidatedTrace::prepare bounds the four-bit digits, permitting pair compaction.
            let pairs = (packed | (packed >> 4)) & 0x00ff_00ff;
            return ((pairs | (pairs >> 8)) & 0xffff) | (usize::from(bytes[4]) << 16);
        }
        let count = self.ram.columns().len();
        let mut index = 0;
        let mut shift = 0;
        for (&digit, &width) in self.ram.bytes()[cycle * count..(cycle + 1) * count]
            .iter()
            .zip(self.ram.widths())
        {
            index |= usize::from(digit) << shift;
            shift += width;
        }
        index
    }

    #[inline]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "crate-visible contract for the subsequent memory-core items"
        )
    )]
    pub(crate) fn registers(&self, cycle: usize) -> [usize; 3] {
        self.register_store.registers(cycle)
    }
    #[inline]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "crate-visible contract for the subsequent memory-core items"
        )
    )]
    pub(crate) fn store(&self, cycle: usize) -> bool {
        self.register_store.store(cycle)
    }
}

/// Lift the chosen trace word once per cycle, without reading source digits.
/// Its protocol meaning and the choice of bit weights are the caller's.
pub fn inc_lift<S: CycleSource>(
    trace: &ValidatedTrace<S>,
    word: usize,
    lift: &BitLinearMap<F128>,
) -> Result<Vec<F128>, MemoryError> {
    let source = trace.source();
    if word >= source.trace_words() {
        return Err(MemoryError::Word {
            word,
            words: source.trace_words(),
        });
    }
    let chunks = CycleChunks::new(source.cycles().ilog2() as usize, 0)?;
    let mut output = unsafe_allocate_zero_vec(source.cycles());
    output
        .par_chunks_mut(chunks.chunk_len())
        .enumerate()
        .for_each(|(chunk, values)| {
            for (offset, value) in values.iter_mut().enumerate() {
                *value =
                    lift.evaluate(source.trace_word(word, chunk * chunks.chunk_len() + offset));
            }
        });
    Ok(output)
}

/// Fold `2^m` packed words at an `n <= m` coordinate point, low bit first:
/// `out[c] = sum_low eq(point, low) * lift(words[c * 2^n + low])`.
/// An empty point lifts each word separately.
pub fn fold_words(
    words: &[u64],
    lift: &BitLinearMap<F128>,
    point: &[F128],
) -> Result<Vec<F128>, MemoryError> {
    if !words.len().is_power_of_two() || point.len() > words.len().ilog2() as usize {
        return Err(MemoryError::Words {
            words: words.len(),
            point: point.len(),
        });
    }
    let chunks = CycleChunks::new(point.len(), 0)?;
    let (low, high) = chunks.split_point(point)?;
    let low = eq_table(low, None);
    let high = eq_table(high, None);
    let mut output = unsafe_allocate_zero_vec(words.len() / chunks.len());
    output
        .par_iter_mut()
        .zip(words.par_chunks(chunks.len()))
        .for_each(|(value, words)| {
            let block =
                |(index, words): (usize, &[u64])| fold_word_block(words, lift, &low) * high[index];
            *value = if chunks.len() >= 32768 && rayon::current_num_threads() > 1 {
                words
                    .par_chunks(chunks.chunk_len())
                    .enumerate()
                    .map(|(chunk, words)| {
                        let first_block = chunk * chunks.chunk_len() / low.len();
                        words
                            .chunks(low.len())
                            .enumerate()
                            .map(|(index, words)| block((first_block + index, words)))
                            .fold(F128::from_raw(0), |a, b| a + b)
                    })
                    .reduce(|| F128::from_raw(0), |a, b| a + b)
            } else {
                words
                    .chunks(low.len())
                    .enumerate()
                    .map(block)
                    .fold(F128::from_raw(0), |a, b| a + b)
            };
        });
    Ok(output)
}

fn fold_word_block(words: &[u64], lift: &BitLinearMap<F128>, weights: &[F128]) -> F128 {
    let mut sums = [F128Accumulator::default(); 4];
    let (word_chunks, word_tail) = words.as_chunks::<4>();
    let (weight_chunks, weight_tail) = weights.as_chunks::<4>();
    for (words, weights) in word_chunks.iter().zip(weight_chunks) {
        for i in 0..4 {
            sums[i].fmadd(lift.evaluate(words[i]), weights[i]);
        }
    }
    for (&word, &weight) in word_tail.iter().zip(weight_tail) {
        sums[0].fmadd(lift.evaluate(word), weight);
    }
    let mut sum = sums[0];
    for part in &sums[1..] {
        sum.merge(*part);
    }
    sum.reduce()
}

/// Largest equality-table piece of [`AddressWeights`]: two pieces cover a
/// 25-bit RAM address with one multiplication, and a piece's 8192 entries stay
/// in L2.
const ADDRESS_PIECE_BITS: usize = 13;

pub(crate) struct AddressWeights<'a> {
    memory: &'a MemoryTrace,
    /// Bits per piece; the last piece may be narrower.
    width: usize,
    tables: Vec<Vec<F128>>,
}

impl<'a> AddressWeights<'a> {
    pub(crate) fn new(memory: &'a MemoryTrace, point: &[F128]) -> Result<Self, MemoryError> {
        if point.len() != memory.address_bits() {
            return Err(MemoryError::PointLength {
                expected: memory.address_bits(),
                actual: point.len(),
            });
        }
        let width = point
            .len()
            .div_ceil(point.len().div_ceil(ADDRESS_PIECE_BITS).max(1))
            .max(1);
        let tables = point
            .chunks(width)
            .map(|point| eq_table(point, None))
            .collect();
        Ok(Self {
            memory,
            width,
            tables,
        })
    }

    #[inline]
    pub(crate) fn value(&self, cycle: usize) -> F128 {
        self.at(self.memory.index(cycle))
    }

    /// `eq(point, address)` for an address in the domain.
    #[inline]
    pub(crate) fn at(&self, mut address: usize) -> F128 {
        let mut result = self.tables[0][address & (self.tables[0].len() - 1)];
        address >>= self.width;
        for table in &self.tables[1..] {
            result *= table[address & (table.len() - 1)];
            address >>= self.width;
        }
        result
    }
}

/// Return `eq(point, addr_j)` per cycle.
pub fn address_column(memory: &MemoryTrace, point: &[F128]) -> Result<Vec<F128>, MemoryError> {
    let weights = AddressWeights::new(memory, point)?;
    let chunks = CycleChunks::new(memory.cycles().ilog2() as usize, 0)?;
    let mut output = unsafe_allocate_zero_vec(memory.cycles());
    output
        .par_chunks_mut(chunks.chunk_len())
        .enumerate()
        .for_each(|(chunk, values)| {
            for (offset, value) in values.iter_mut().enumerate() {
                *value = weights.value(chunk * chunks.chunk_len() + offset);
            }
        });
    Ok(output)
}

/// Cycle equality weights, equality at the predecessor (zero at cycle 0), or
/// equality at the cycle `distance` later (zero past the last cycle), the
/// zicclsm `E_prev,d(u) = [u+d < T] eq(point, u+d)`.
#[derive(Debug, Clone, Copy)]
pub enum RowWeight<'a> {
    Eq(&'a [F128]),
    Next(&'a [F128]),
    Previous(&'a [F128], usize),
}

/// Sum cycle weights by the plan's cached bytecode row, using two half tables.
pub fn row_weights<S: CycleSource>(
    plan: &ScatterPlan<S>,
    weight: RowWeight<'_>,
) -> Result<Vec<F128>, MemoryError> {
    let weights = CycleWeights::new(plan.cycles(), weight)?;
    let [table] = plan.scatter(|cycle| [weights.value(cycle)]);
    Ok(table)
}

/// One row weight per cycle from two half equality tables.
#[derive(Debug)]
pub struct CycleWeights {
    low: Vec<F128>,
    high: Vec<F128>,
    low_bits: usize,
    cycles: usize,
    back: usize,
    ahead: usize,
}

impl CycleWeights {
    /// Checks that `cycles` is a power of two and the point has `log2(cycles)` coordinates.
    pub fn new(cycles: usize, weight: RowWeight<'_>) -> Result<Self, MemoryError> {
        Self::build(cycles, weight, None)
    }

    /// Every weight times `scale`, folded into the low table's construction
    /// at no extra pass. Checks the same geometry as [`Self::new`].
    pub fn scaled(cycles: usize, weight: RowWeight<'_>, scale: F128) -> Result<Self, MemoryError> {
        Self::build(cycles, weight, Some(scale))
    }

    fn build(
        cycles: usize,
        weight: RowWeight<'_>,
        scale: Option<F128>,
    ) -> Result<Self, MemoryError> {
        if !cycles.is_power_of_two() {
            return Err(MemoryError::Cycles {
                group: "cycle weights",
                expected: cycles.next_power_of_two(),
                actual: cycles,
            });
        }
        let (point, back, ahead) = match weight {
            RowWeight::Eq(point) => (point, 0, 0),
            RowWeight::Next(point) => (point, 1, 0),
            RowWeight::Previous(point, distance) => (point, 0, distance),
        };
        let expected = cycles.ilog2() as usize;
        if point.len() != expected {
            return Err(MemoryError::PointLength {
                expected,
                actual: point.len(),
            });
        }
        let chunks = CycleChunks::new(expected, 0)?;
        let (low, high) = chunks.split_point(point)?;
        Ok(Self {
            low: eq_table(low, scale),
            high: eq_table(high, None),
            low_bits: chunks.low_bits(),
            cycles,
            back,
            ahead,
        })
    }

    /// The weight of `cycle`, zero when its shifted cycle leaves the trace.
    #[inline]
    pub fn value(&self, cycle: usize) -> F128 {
        self.factors(cycle)
            .map_or(F128::from_raw(0), |(low, high)| low * high)
    }

    /// The two half-table factors whose product is the weight of `cycle`, for
    /// callers that accumulate products unreduced, or `None` when its shifted
    /// cycle leaves the trace.
    #[inline]
    pub fn factors(&self, cycle: usize) -> Option<(F128, F128)> {
        cycle
            .checked_add(self.ahead)
            .and_then(|index| index.checked_sub(self.back))
            .filter(|&index| index < self.cycles)
            .map(|index| {
                (
                    self.low[index & (self.low.len() - 1)],
                    self.high[index >> self.low_bits],
                )
            })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "invalid fixtures and contract failures fail the test"
)]
mod tests {
    use super::{CycleWeights, MemoryError, MemoryTrace, RowWeight};
    use crate::source::{CycleSource, PrepareRequest, ValidatedTrace};
    use binary_jolt_arith::Configuration;
    use jolt_field::F128;
    use std::sync::Arc;

    const ADDRESSES: [usize; 16] = [
        0, 1, 0, 1, 3, 0x13, 0x31, 0x10203, 0xfffff, 0xf000, 0xff00, 0xf0f0, 0x80000, 0x1248f,
        0xfedcb, 0x88888,
    ];
    const REGISTERS: [[usize; 3]; 8] = [
        [1, 2, 3],
        [3, 4, 0],
        [0, 5, 6],
        [6, 7, 8],
        [8, 9, 10],
        [10, 11, 12],
        [12, 13, 14],
        [14, 15, 16],
    ];
    const STORES: [bool; 8] = [true, false, true, true, false, false, false, false];

    struct Fixture {
        widths: Vec<usize>,
        cycles: usize,
    }

    impl CycleSource for Fixture {
        fn cycles(&self) -> usize {
            self.cycles
        }
        fn trace_words(&self) -> usize {
            0
        }
        fn trace_word(&self, _: usize, _: usize) -> u64 {
            0
        }
        fn bytecode_rows(&self) -> usize {
            ADDRESSES.len()
        }
        fn bytecode_words(&self) -> usize {
            0
        }
        fn bytecode_word(&self, _: usize, _: usize) -> u64 {
            0
        }
        fn bytecode_index(&self, cycle: usize) -> usize {
            cycle % ADDRESSES.len()
        }
        fn digit_columns(&self) -> usize {
            self.widths.len() + 4
        }
        fn bits(&self, column: usize) -> usize {
            self.widths.get(column).copied().unwrap_or_else(|| {
                if column < self.widths.len() + 3 {
                    5
                } else {
                    0
                }
            })
        }
        fn by_row(&self, _: usize) -> bool {
            true
        }
        fn digit(&self, column: usize, cycle: usize) -> Option<usize> {
            self.row_digit(column, cycle % ADDRESSES.len())
        }
        fn row_digit(&self, column: usize, row: usize) -> Option<usize> {
            if column < self.widths.len() {
                Some(
                    (ADDRESSES[row % ADDRESSES.len()]
                        >> self.widths[..column].iter().sum::<usize>())
                        & ((1 << self.widths[column]) - 1),
                )
            } else if column < self.widths.len() + 3 {
                Some(REGISTERS[row % 8][column - self.widths.len()])
            } else {
                STORES[row % 8].then_some(0)
            }
        }
    }

    #[test]
    fn memory_reads_and_separate_register_store_ownership() {
        for cycles in [16, 256] {
            for widths in [vec![1], vec![4, 4], vec![8, 4], vec![4; 5], vec![8, 8, 4]] {
                let bits = widths.iter().sum::<usize>();
                let columns = widths.len();
                let source = Arc::new(Fixture { widths, cycles });
                let (_, mut groups) = ValidatedTrace::prepare(
                    source,
                    PrepareRequest {
                        present: vec![(0..columns).collect(), (columns..columns + 3).collect()],
                        optional: vec![vec![columns + 3]],
                    },
                )
                .unwrap();
                let registers = groups.present.pop().unwrap();
                let ram = groups.present.pop().unwrap();
                let store = groups.optional.pop().unwrap();
                let pointer = ram.bytes().as_ptr();
                let memory = Arc::new(
                    MemoryTrace::new(Configuration::RV64I, ram, registers, store).unwrap(),
                );
                for cycle in 0..cycles {
                    assert_eq!(
                        memory.index(cycle),
                        ADDRESSES[cycle % ADDRESSES.len()] & ((1 << bits) - 1)
                    );
                    assert_eq!(memory.registers(cycle), REGISTERS[cycle % 8]);
                    assert_eq!(memory.store(cycle), STORES[cycle % 8]);
                }
                let retained = Arc::clone(&memory.register_store);
                let ram = MemoryTrace::into_ram_chunks(memory).unwrap();
                assert_eq!(ram.bytes().as_ptr(), pointer);
                assert_eq!(retained.registers(1), [3, 4, 0]);
                assert!(retained.store(0));
            }
        }
    }

    // keep: (b) cycle weights reject a count that is not a padded power of two instead of panicking
    #[test]
    fn cycle_weights_require_a_power_of_two_domain() {
        let zero = F128::from_raw(0);
        for cycles in [0, 3] {
            assert!(matches!(
                CycleWeights::new(cycles, RowWeight::Eq(&[zero])),
                Err(MemoryError::Cycles { actual, .. }) if actual == cycles
            ));
        }
        assert!(CycleWeights::new(2, RowWeight::Eq(&[zero])).is_ok());
    }
}
