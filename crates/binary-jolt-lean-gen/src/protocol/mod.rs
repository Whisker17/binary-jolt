//! The protocol files read from `binary-jolt-verifier` and checked against its batch structs
//! and schedule: `Protocol/Catalogue/Ids.lean` (the id enums and the base path),
//! `Tests/Protocol/Samples.lean` (the sample layouts), `Tests/Protocol/Batches.lean` (the
//! hand-written `Protocol/Catalogue/Batches.lean` against Rust's batches at every sample),
//! `Tests/Protocol/Expr.lean` (Rust evaluations of the claim expressions),
//! `Tests/Protocol/Succinct.lean` (Rust evaluations of the succinct polynomials),
//! `Tests/Protocol/Bytecode.lean` and `Tests/Protocol/BytecodeFolds.lean` (Rust's packed bytecode
//! sheet, bytecode folds and final row),
//! `Tests/Protocol/Layout.lean` (Rust's committed column map), `Tests/Protocol/Routes.lean`
//! (fingerprints of Rust's lane route tensors; `route_export` compares the full tensors that
//! `ExportRoutes.lean` writes), `Tests/Protocol/Flow.lean` (the
//! Rust claim flow against `Protocol/Catalogue/Flow.lean`), and `Tests/Protocol/Catalogue.lean`
//! (a `#check` of every Lean name the protocol catalogue cites, and typed checks of the batch
//! grouping).
//!
//! Every `match` on a Rust id enum in this module lists each variant, so a new Rust variant
//! stops the generator from compiling until it is documented and classified.
#![deny(clippy::wildcard_enum_match_arm)]

mod arity;
mod base_path;
mod batches;
mod bytecode_tables;
mod bytecode_tests;
mod catalogue;
mod configured_tests;
mod expr_tests;
mod flow;
mod flow_tests;
mod grouping;
mod id_enum;
mod ids;
mod io_suffix;
mod layout_tests;
mod layouts;
mod lean_names;
mod lean_term;
mod ledger;
mod opening_point_tests;
mod opening_points;
mod route_export;
mod route_tests;
mod scoped;
mod succinct_tests;
mod succinct_uses;
mod windows;

pub use batches::{
    render_protocol_batches_tests, render_protocol_expected, PROTOCOL_BATCHES_TESTS_PATH,
    PROTOCOL_EXPECTED_PATH,
};
pub use bytecode_tests::{
    render_protocol_bytecode_folds_tests, render_protocol_bytecode_tests,
    PROTOCOL_BYTECODE_FOLDS_TESTS_PATH, PROTOCOL_BYTECODE_TESTS_PATH,
};
pub use configured_tests::{
    render_protocol_configured_bytecode_tests, render_protocol_configured_route_tests,
    PROTOCOL_CONFIGURED_BYTECODE_TESTS_PATH, PROTOCOL_CONFIGURED_ROUTES_TESTS_PATH,
};
pub use expr_tests::{render_protocol_expr_tests, PROTOCOL_EXPR_TESTS_PATH};
pub use flow_tests::{render_protocol_flow_tests, PROTOCOL_FLOW_TESTS_PATH};
pub use grouping::{render_protocol_catalogue_tests, PROTOCOL_CATALOGUE_TESTS_PATH};
pub use ids::{render_protocol_ids, PROTOCOL_IDS_PATH};
pub use layout_tests::{
    render_layout_widths, render_protocol_layout_tests, LAYOUT_WIDTHS_PATH,
    PROTOCOL_LAYOUT_TESTS_PATH,
};
pub use layouts::{render_protocol_samples, PROTOCOL_SAMPLES_PATH};
pub use opening_point_tests::{
    render_protocol_opening_points, render_registered_openings, PROTOCOL_OPENING_POINTS_PATH,
    REGISTERED_OPENINGS_PATH,
};
pub use route_export::check_route_export;
pub use route_tests::{render_protocol_route_tests, PROTOCOL_ROUTES_TESTS_PATH};
pub use succinct_tests::{render_protocol_succinct_tests, PROTOCOL_SUCCINCT_TESTS_PATH};
