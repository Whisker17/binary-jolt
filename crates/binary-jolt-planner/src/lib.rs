//! The offline WHIR schedule planner: the one owner of the Johnson-regime schedule law,
//! exact phase certification, committed-mode selection, composition and family bounds.
//!
//! It certifies and searches schedules with exact rationals and big-integer comparisons;
//! floats only propose candidates. Its output is byte-identical across machines.

pub mod bitz_inventory;
mod bounds;
mod cache;
#[cfg(feature = "test-utils")]
pub mod catalogue;
mod certificate;
mod compose;
mod cost;
mod emit;
mod exact;
mod families;
mod geometry;
mod grinding_report;
mod join;
mod levels;
mod phases;
mod prover_time;
mod report;
mod row;
mod rust_table;
mod search;
#[cfg(feature = "test-utils")]
pub mod sweeps;

pub use certificate::{check, Certified};
pub use compose::{certify_cell, CellBound, CellError, CellInventory, SegmentEnvelope};
pub use emit::{manifest_text, parse_manifest, Manifest, ManifestError};
pub use exact::Dyadic;
pub use families::families_report;
#[cfg(feature = "test-utils")]
pub use grinding_report::family_levels;
pub use grinding_report::{grinding_census, CensusError};
pub use phases::{Phase, Site};
pub use report::{compose_report, join_report, openings, table, Openings, ReportError};
pub use row::{Row, RowId};
pub use rust_table::{
    johnson_committed_table, johnson_tables, johnson_tables_from, Table, JOHNSON_COMMAND,
};
pub use search::{generate, jobs, parameter_sets, trace_parameter_sets};
