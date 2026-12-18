//! Grouped producer input for committed record placement.

use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_arith::integer::MOpcode;

use crate::integer::{IntegerRecords, IntegerWitnessError};

/// One live class in opcode bucket order, ready for committed record placement.
/// Pointer digits are record-major, low chunk first, with the public shared
/// P7 geometry.
#[derive(Clone, Debug)]
pub struct GroupedBlock<'a> {
    pub opcode: MOpcode,
    pub cycles: &'a [u32],
    pub advice: &'a [u64],
    pub pointer: Pointer,
    pub pointer_digits: Vec<u16>,
}

impl GroupedBlock<'_> {
    pub fn live(&self) -> usize {
        self.cycles.len()
    }
}

/// G2's writer input: present class blocks in opcode bucket order, borrowing
/// retained advice and cycles, with live counts and digits of the public
/// placement's shared P7 pointer. No virtual word is copied or instruction encoded.
pub fn grouped<'a>(
    records: &'a IntegerRecords,
    pointer: &Pointer,
) -> Result<Vec<GroupedBlock<'a>>, IntegerWitnessError> {
    MOpcode::ALL
        .into_iter()
        .filter(|&op| !records.cycles(op).is_empty())
        .map(|opcode| {
            let cycles = records.cycles(opcode);
            let mut pointer_digits = Vec::with_capacity(cycles.len() * pointer.widths().len());
            for &cycle in cycles {
                for digit in pointer.digit_iter(u64::from(cycle))? {
                    pointer_digits.push(digit as u16);
                }
            }
            Ok(GroupedBlock {
                opcode,
                cycles,
                advice: records.advice(opcode),
                pointer: pointer.clone(),
                pointer_digits,
            })
        })
        .collect()
}
