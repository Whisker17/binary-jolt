//! Worked examples for the Rust and Lean placement checks.

use crate::integer::MOpcode;

/// Rows are (opcode, capacity, count). Tiles are (opcode, local start,
/// shared start, log height) in live order.
pub struct Example {
    pub rows: [(MOpcode, u32, u32); 2],
    pub tiles: [(MOpcode, u64, u64, u32); 3],
    pub shared_spans: &'static [u32],
    pub segment_upper_starts: &'static [u64],
    pub in_word_upper_starts: &'static [u64],
}

pub const B: Example = Example {
    rows: [(MOpcode::MUL, 4, 3), (MOpcode::MULH, 1, 1)],
    tiles: [
        (MOpcode::MUL, 0, 0, 1),
        (MOpcode::MUL, 2, 2, 0),
        (MOpcode::MULH, 0, 3, 0),
    ],
    shared_spans: &[2, 0],
    segment_upper_starts: &[],
    in_word_upper_starts: &[],
};

pub const D: Example = Example {
    rows: [(MOpcode::MUL, 18, 17), (MOpcode::MULW, 4, 4)],
    tiles: [
        (MOpcode::MUL, 0, 0, 4),
        (MOpcode::MULW, 0, 16, 2),
        (MOpcode::MUL, 16, 20, 0),
    ],
    shared_spans: &[4, 2, 1],
    segment_upper_starts: &[0, 16],
    in_word_upper_starts: &[0, 20],
};

pub const D_REBOUND: Example = Example {
    rows: [(MOpcode::MUL, 18, 18), (MOpcode::MULW, 4, 4)],
    tiles: [D.tiles[0], D.tiles[1], (MOpcode::MUL, 16, 20, 1)],
    ..D
};
