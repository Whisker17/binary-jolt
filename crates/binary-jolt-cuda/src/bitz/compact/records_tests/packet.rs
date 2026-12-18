//! CPU references for compact records. Test adapters can include this module by path
//! and pass raw packet slices without constructing a device allocation.

use crate::bitz::compact::CLASS_WORDS;
use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_verifier::bitz::piop::RecordCounts;

/// Enumerate global ranks by bit plane, independently of the planner's sorted tiles.
pub(super) fn shared_ranks(counts: &RecordCounts) -> Vec<(MOpcode, usize)> {
    let mut ranks = Vec::new();
    for bit in (0..u64::BITS).rev() {
        let size = 1_u64 << bit;
        for (opcode, &count) in MOpcode::ALL.into_iter().zip(counts) {
            if count & size != 0 {
                let end = count - count % size;
                ranks.extend((end - size..end).map(|rank| (opcode, rank as usize)));
            }
        }
    }
    ranks
}

pub(super) fn logical_row(opcode: MOpcode, record: &Record) -> Vec<u8> {
    let class = opcode.class();
    let mut bytes = vec![0; class.logical_bits().div_ceil(8) as usize];
    for view in class.views() {
        let value = view.kind.value(class.width(), record);
        for bit in 0..view.kind.width(class.width()) {
            let index = (view.offset + bit) as usize;
            bytes[index / 8] |= ((value >> bit & 1) as u8) << (index % 8);
        }
    }
    bytes
}

/// Read the compact packet as a logical bit cube, including the dummy suffix of each class.
pub(super) fn unpack_bits(
    payload: &[u8],
    classes: &[u64],
    rectangles: &[u64],
    log_bits: usize,
) -> Vec<u64> {
    let mut words = vec![0; (1_usize << log_bits).div_ceil(64)];
    let (rectangles, remainder) = rectangles.as_chunks::<5>();
    assert_eq!(remainder, [0_u64; 0]);
    for &[class, first, width_log, size_log, offset] in rectangles {
        let base = class as usize * CLASS_WORDS;
        let descriptor = &classes[base..base + CLASS_WORDS];
        assert!(descriptor[6].is_multiple_of(8));
        let width = 1_u64 << width_log;
        assert_eq!(1_u64 << size_log, width * descriptor[3]);
        for row in 0..descriptor[3] {
            for column in 0..width {
                let bit = first + column;
                if bit >= descriptor[4] {
                    continue;
                }
                let set = if row < descriptor[2] {
                    let byte = descriptor[0] + row * descriptor[5] + bit / 8;
                    payload[byte as usize] >> (bit % 8) & 1 != 0
                } else {
                    let word = descriptor[6] / 8 + bit / 64;
                    classes[word as usize] >> (bit % 64) & 1 != 0
                };
                if set {
                    let dest = (offset + row * width + column) as usize;
                    words[dest / 64] |= 1 << (dest % 64);
                }
            }
        }
    }
    words
}
