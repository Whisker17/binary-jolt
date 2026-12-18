//! A router shape's words, selectors and table positions, read one cycle at a time.

use binary_jolt_kernels::router::shape::{BitEntry, RouterShape, SlotVariable, WordSource};
use binary_jolt_kernels::source::CycleSource;

/// The position of a source bit and a packed selector in the shape's fold table.
pub fn table_index(shape: &RouterShape, source: usize, selector: usize) -> usize {
    let mut shifts = [0; 3];
    for factor in 1..shape.factors().len() {
        shifts[factor] = shifts[factor - 1] + shape.factors()[factor - 1].slots.len();
    }
    let bits = shape
        .slot_map()
        .iter()
        .map(|&(_, variable)| match variable {
            SlotVariable::Bit(bit) => source >> bit,
            SlotVariable::Word(bit) => source >> (6 + bit),
            SlotVariable::Selector { factor, bit } => selector >> (shifts[factor] + bit),
        });
    bits.enumerate()
        .fold(0, |index, (position, bit)| index | ((bit & 1) << position))
}

/// The factor digits packed low factor first, or `None` if any is absent.
pub fn selector(source: &impl CycleSource, shape: &RouterShape, cycle: usize) -> Option<usize> {
    let (mut value, mut shift) = (0, 0);
    for factor in shape.factors() {
        value |= source.digit(factor.column, cycle)? << shift;
        shift += factor.slots.len();
    }
    Some(value)
}

pub fn source_word(source: &impl CycleSource, word: &WordSource, cycle: usize) -> u64 {
    let entries = match word {
        WordSource::Trace(index) => return source.trace_word(*index, cycle),
        WordSource::Bytecode(index) => {
            return source.bytecode_word(*index, source.bytecode_index(cycle))
        }
        WordSource::Zero => return 0,
        WordSource::Bits(entries) => entries,
    };
    entries.iter().enumerate().fold(0, |value, (bit, entry)| {
        let set = match *entry {
            BitEntry::Indicator { column, value } => source.digit(column, cycle) == Some(value),
            BitEntry::DigitBit { column, bit } => source
                .digit(column, cycle)
                .is_some_and(|digit| (digit >> bit) & 1 != 0),
            BitEntry::One => true,
            BitEntry::Zero => false,
        };
        value | (u64::from(set) << bit)
    })
}
