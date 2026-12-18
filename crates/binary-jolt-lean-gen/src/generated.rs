//! The list of generated files and the writer that `main` runs.
//!
//! `write_generated` renders every file before it writes any, so a renderer error leaves the
//! tree unchanged. A renderer that checks that the files it cites exist (`protocol::ledger`'s
//! path check) skips the files of this list, which the same run writes, so the generator can
//! recreate a generated file that is missing.

use std::{error::Error, fs, path::Path};

use crate::lane::{render_lane_table, render_lane_vectors, LANE_TABLE_PATH, LANE_VECTORS_PATH};
use crate::protocol::{
    render_layout_widths, render_protocol_batches_tests, render_protocol_bytecode_folds_tests,
    render_protocol_bytecode_tests, render_protocol_catalogue_tests,
    render_protocol_configured_bytecode_tests, render_protocol_configured_route_tests,
    render_protocol_expected, render_protocol_expr_tests, render_protocol_flow_tests,
    render_protocol_ids, render_protocol_layout_tests, render_protocol_opening_points,
    render_protocol_route_tests, render_protocol_samples, render_protocol_succinct_tests,
    render_registered_openings, LAYOUT_WIDTHS_PATH, PROTOCOL_BATCHES_TESTS_PATH,
    PROTOCOL_BYTECODE_FOLDS_TESTS_PATH, PROTOCOL_BYTECODE_TESTS_PATH,
    PROTOCOL_CATALOGUE_TESTS_PATH, PROTOCOL_CONFIGURED_BYTECODE_TESTS_PATH,
    PROTOCOL_CONFIGURED_ROUTES_TESTS_PATH, PROTOCOL_EXPECTED_PATH, PROTOCOL_EXPR_TESTS_PATH,
    PROTOCOL_FLOW_TESTS_PATH, PROTOCOL_IDS_PATH, PROTOCOL_LAYOUT_TESTS_PATH,
    PROTOCOL_OPENING_POINTS_PATH, PROTOCOL_ROUTES_TESTS_PATH, PROTOCOL_SAMPLES_PATH,
    PROTOCOL_SUCCINCT_TESTS_PATH, REGISTERED_OPENINGS_PATH,
};
use crate::whir::{render_registration, render_tables, REGISTRATION_PATH, TABLES_PATH};
use crate::words::{
    render_rows_vectors, render_words_vectors, ROW_VECTORS_PATH, WORDS_VECTORS_PATH,
};
use crate::{
    render_decode, render_decode_tests, render_field_vectors, render_table_catalogue,
    render_table_configuration, render_table_forms, render_table_lines, DECODE_PATH,
    DECODE_TESTS_PATH, DECODE_TEST_FILES, FIELD_VECTORS_PATH, TABLE_CATALOGUE_PATH,
    TABLE_CONFIGURATION_PATH, TABLE_FORMS_PATH, TABLE_LINES_PATH,
};

/// A renderer of one generated file.
pub type Render = fn() -> Result<String, Box<dyn Error>>;

/// The generated files other than the decode tests, relative to `BinaryJoltQed/`, with their
/// renderers. [`generated`] lists every generated file.
pub const GENERATED: [(&str, Render); 30] = [
    (REGISTRATION_PATH, render_registration),
    (TABLES_PATH, render_tables),
    (ROW_VECTORS_PATH, render_rows_vectors),
    (WORDS_VECTORS_PATH, render_words_vectors),
    (LANE_TABLE_PATH, render_lane_table),
    (LANE_VECTORS_PATH, render_lane_vectors),
    (TABLE_CATALOGUE_PATH, render_table_catalogue),
    (TABLE_CONFIGURATION_PATH, render_table_configuration),
    (TABLE_LINES_PATH, render_table_lines),
    (TABLE_FORMS_PATH, render_table_forms),
    (DECODE_PATH, render_decode),
    (DECODE_TESTS_PATH, render_decode_tests),
    (FIELD_VECTORS_PATH, || Ok(render_field_vectors())),
    (PROTOCOL_IDS_PATH, render_protocol_ids),
    (REGISTERED_OPENINGS_PATH, render_registered_openings),
    (PROTOCOL_OPENING_POINTS_PATH, render_protocol_opening_points),
    (PROTOCOL_SAMPLES_PATH, render_protocol_samples),
    (PROTOCOL_EXPECTED_PATH, render_protocol_expected),
    (PROTOCOL_BATCHES_TESTS_PATH, render_protocol_batches_tests),
    (PROTOCOL_EXPR_TESTS_PATH, render_protocol_expr_tests),
    (PROTOCOL_SUCCINCT_TESTS_PATH, render_protocol_succinct_tests),
    (PROTOCOL_LAYOUT_TESTS_PATH, render_protocol_layout_tests),
    (LAYOUT_WIDTHS_PATH, render_layout_widths),
    (PROTOCOL_ROUTES_TESTS_PATH, render_protocol_route_tests),
    (PROTOCOL_FLOW_TESTS_PATH, render_protocol_flow_tests),
    (PROTOCOL_BYTECODE_TESTS_PATH, render_protocol_bytecode_tests),
    (
        PROTOCOL_BYTECODE_FOLDS_TESTS_PATH,
        render_protocol_bytecode_folds_tests,
    ),
    (
        PROTOCOL_CONFIGURED_BYTECODE_TESTS_PATH,
        render_protocol_configured_bytecode_tests,
    ),
    (
        PROTOCOL_CONFIGURED_ROUTES_TESTS_PATH,
        render_protocol_configured_route_tests,
    ),
    (
        PROTOCOL_CATALOGUE_TESTS_PATH,
        render_protocol_catalogue_tests,
    ),
];

/// Every generated file, relative to `BinaryJoltQed/`, with its renderer, in write order.
pub fn generated() -> impl Iterator<Item = &'static (&'static str, Render)> {
    GENERATED.iter().chain(DECODE_TEST_FILES.iter())
}

/// Whether `path`, relative to the repository root, is a generated file.
pub(crate) fn is_generated(path: &str) -> bool {
    generated().any(|(generated, _)| path.strip_prefix("BinaryJoltQed/") == Some(*generated))
}

/// Renders every generated file, then writes each one under `root` (the `BinaryJoltQed/`
/// directory) whose contents differ, creating missing files and directories.
///
/// # Errors
///
/// Fails when a renderer fails, before anything is written, or when a write fails.
pub fn write_generated(root: &Path) -> Result<(), Box<dyn Error>> {
    let rendered = generated()
        .map(|(path, render)| Ok((*path, render()?)))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    for (path, contents) in rendered {
        let target = root.join(path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::read(&target).ok().as_deref() != Some(contents.as_bytes()) {
            fs::write(target, contents)?;
        }
    }
    Ok(())
}
