//! The committed Lean files are exactly what the generator renders from the current tables, and
//! the writer recreates a generated file that is missing from its output tree.
#![expect(
    clippy::unwrap_used,
    reason = "the committed files and the tables must be readable"
)]

use std::{fs, path::Path};

use binary_jolt_lean_gen::{generated, write_generated};

// keep: (d) committed Lean extraction matches the Rust arithmetization
#[test]
fn committed_lean_matches_the_tables() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../BinaryJoltQed");
    for (path, render) in generated() {
        let committed = fs::read_to_string(root.join(path)).unwrap();
        assert!(
            committed == render().unwrap(),
            "{path} is stale; run `cargo run -p binary-jolt-lean-gen`"
        );
    }
}

// keep: (a) `write_generated` writes every file into an empty tree and recreates a deleted one.
// The catalogue's path check still reads the source checkout here, so the path-check regression
// of review 2, finding 7 is covered by `ledger::tests::path_check_skips_generated_files_only`.
#[test]
fn generator_recreates_a_deleted_file() {
    let root = std::env::temp_dir().join(format!("bjq-lean-gen-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    write_generated(&root).unwrap();
    let flow = root.join("BinaryJoltQed/Tests/Protocol/Flow.lean");
    let expected = fs::read_to_string(&flow).unwrap();
    fs::remove_file(&flow).unwrap();
    write_generated(&root).unwrap();
    let recreated = fs::read_to_string(&flow).unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert!(recreated == expected, "the recreated file differs");
}
