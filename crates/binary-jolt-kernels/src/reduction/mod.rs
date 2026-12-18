//! Weighted committed-bit tables and their low-variable-first claim reduction.

mod bits;
mod core;
mod cpu;
mod map;
mod packed;
mod tables;

pub use bits::{
    BitsFinish, BitsFinishValues, BitsReductionCore, BitsReductionEngine, BitsReductionInputs,
    BitsReductionPlan, PendingBitsFinish, PendingBitsRound, BITS_LEGS,
};
pub use core::{
    PendingReductionFinish, PendingReductionRound, ReductionCore, ReductionEngine, ReductionFinish,
    ReductionLeg, ReductionRound, ReductionRoundLeg,
};
pub use map::ColumnMap;
pub use packed::PackedBitsWeights;
pub use tables::g_pass_digits;

use crate::par::ParError;
use crate::round::RoundError;
use binary_jolt_arith::{MAX_LOG_SHEETS, SHEET_COLUMNS};
use jolt_field::F128;
use thiserror::Error;

fn column_sheets(columns: usize) -> Option<usize> {
    (0..=MAX_LOG_SHEETS)
        .map(|log_sheets| 1 << log_sheets)
        .find(|&sheets| columns == SHEET_COLUMNS * sheets)
}

/// Rejected reduction geometry or a diagnostic claim mismatch.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReductionError {
    #[error("reduction has {actual} tables, expected {expected}")]
    TableCount { expected: usize, actual: usize },
    #[error("functional {functional} selects column {column} outside {columns} columns")]
    WeightColumn {
        functional: usize,
        column: usize,
        columns: usize,
    },
    #[error("packed geometry {cycles} cycles by {sheets} sheets overflows")]
    PackedGeometry { cycles: usize, sheets: usize },
    #[error("packed source has {actual} rows, expected {expected}")]
    PackedRows { expected: usize, actual: usize },
    #[error("{count} weight vectors exceed the maximum of four")]
    WeightCount { count: usize },
    #[error("{count} reduction legs exceed the maximum of eight")]
    LegCount { count: usize },
    #[error("table {table} has invalid length {actual}; expected {expected:?}")]
    TableLength {
        table: usize,
        actual: usize,
        expected: Option<usize>,
    },
    #[error("leg {leg} selects table {table} outside {tables} tables")]
    LegTable {
        leg: usize,
        table: usize,
        tables: usize,
    },
    #[error("leg {leg} point has {actual} coordinates, expected {expected}")]
    LegPoint {
        leg: usize,
        actual: usize,
        expected: usize,
    },
    #[error("weight {weight} has an invalid column count {actual}")]
    WeightLength { weight: usize, actual: usize },
    #[error("map range at {start} of length {length} exceeds the reduction column domain")]
    MapRange { start: usize, length: usize },
    #[error("map ranges overlap at column {column}")]
    MapOverlap { column: usize },
    #[error("map trace word {trace_word} is outside {words} words")]
    MapTraceWord { trace_word: usize, words: usize },
    #[error("map digit column {column} is outside {columns} columns")]
    MapColumn { column: usize, columns: usize },
    #[error("flag group of {count} columns has invalid column and width {offending_column:?}")]
    MapFlags {
        count: usize,
        offending_column: Option<(usize, usize)>,
    },
    #[error("weight {weight} is nonzero on uncovered column {column}")]
    Uncovered { weight: usize, column: usize },
    #[error("leg {leg} claims {expected:?}, but its table gives {actual:?}")]
    Claim {
        leg: usize,
        expected: F128,
        actual: F128,
    },
    #[error("reduction reply has {actual} scalars, expected {expected}")]
    Reply { expected: usize, actual: usize },
    #[error("reduction values require completed rounds")]
    Unfinished,
    #[error(transparent)]
    Round(#[from] RoundError),
    #[error(transparent)]
    Parallel(#[from] ParError),
}
