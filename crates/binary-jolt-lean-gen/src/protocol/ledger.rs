//! The Lean names and the files that the coverage ledger of the Lean model cites, the check that
//! every cited file exists, and the check of the batch grouping of the constraint entries.
//!
//! Each row of `MODEL_ROWS` and `TABLE_ROWS` is one item of the Lean model with the declarations
//! that state it, the theorems about it, and the files that keep it in agreement with Rust.
//! `grouping` records the names in `Tests/Protocol/Catalogue.lean`, whose `#check`s fail on a
//! missing declaration.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::lean_names::{Names, BATCH_STRUCTURES, ENTRIES};
use super::succinct_uses::{step_paths, Family};
use crate::generated::is_generated;

/// The verifier source directory, relative to the repository root, that holds the Rust files of
/// the constraint entries and of the succinct verifier steps.
const VERIFIER_SRC: &str = "crates/binary-jolt-verifier/src";
const UPSTREAM_CLAIMS: &str = "upstream/crates/jolt-claim-expr/src/claims.rs";

/// Fails unless every path exists. A path ending in `.lean` is relative to the Lean source
/// directory `BinaryJoltQed/BinaryJoltQed`. An `upstream/` path is relative to the locked Jolt
/// checkout. Other paths are relative to the repository root.
/// Generated files (`crate::generated`) are skipped: the run that renders this check also
/// writes them, so a missing one is recreated rather than reported.
pub(crate) fn check_paths<S: AsRef<str>>(paths: impl IntoIterator<Item = S>) -> Result<(), String> {
    check_paths_under(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."), paths)
}

/// `check_paths` against the repository root `root`.
fn check_paths_under<S: AsRef<str>>(
    root: &Path,
    paths: impl IntoIterator<Item = S>,
) -> Result<(), String> {
    let mut upstream = None;
    for path in paths {
        let path = path.as_ref();
        let from_root = if Path::new(path)
            .extension()
            .is_some_and(|extension| extension == "lean")
        {
            format!("BinaryJoltQed/BinaryJoltQed/{path}")
        } else {
            path.to_owned()
        };
        if is_generated(&from_root) {
            continue;
        }
        let exists = if let Some(relative) = from_root.strip_prefix("upstream/") {
            if upstream.is_none() {
                let result = Command::new("bash")
                    .arg("BinaryJoltQed/scripts/python311.sh")
                    .current_dir(root)
                    .arg("scripts/locked_jolt.py")
                    .output()
                    .map_err(|error| {
                        format!("could not resolve the locked Jolt checkout: {error}")
                    })?;
                if !result.status.success() {
                    return Err(String::from_utf8_lossy(&result.stderr).trim().to_owned());
                }
                let path = String::from_utf8(result.stdout).map_err(|error| error.to_string())?;
                upstream = Some(PathBuf::from(path.trim()));
            }
            upstream
                .as_ref()
                .is_some_and(|checkout| checkout.join(relative).is_file())
        } else {
            root.join(&from_root).exists()
        };
        if !exists {
            return Err(format!("the generator cites {path}, which does not exist"));
        }
    }
    Ok(())
}

/// Checks that each entry is held by the structure of the first batch that lists it, or by
/// `ConstraintEquations` when no batch does, and that every listed entry is in the entry table.
pub(crate) fn check_grouping() -> Result<(), String> {
    for batch in &BATCH_STRUCTURES {
        for id in batch.entries {
            if !ENTRIES.iter().any(|entry| entry.name == *id) {
                return Err(format!(
                    "batch {} lists {id}, which has no entry",
                    batch.batch
                ));
            }
        }
    }
    for entry in &ENTRIES {
        let structure = entry.field.split('.').next().unwrap_or_default();
        let expected = BATCH_STRUCTURES
            .iter()
            .find(|batch| batch.entries.contains(&entry.name))
            .map_or("ConstraintEquations", |batch| batch.structure);
        if structure != expected {
            return Err(format!(
                "{} sits in {structure}, but its first batch's structure is {expected}",
                entry.name
            ));
        }
    }
    Ok(())
}

/// Checks that every file cited by the constraint entries, the succinct verifier steps and the
/// ledger rows exists.
pub(crate) fn check_cited_paths() -> Result<(), String> {
    check_paths(
        ENTRIES
            .iter()
            .flat_map(|entry| entry.rust.iter().copied())
            .chain(step_paths())
            .map(|file| format!("{VERIFIER_SRC}/{file}")),
    )?;
    check_paths([UPSTREAM_CLAIMS, SUCCINCT_TESTS])?;
    check_paths(
        MODEL_ROWS
            .iter()
            .chain(&TABLE_ROWS)
            .flat_map(|row| row.checked),
    )
}

/// Records the names of the ledger rows in citation order.
pub(crate) fn cite_ledger(names: &mut Names) {
    ledger_section(names);
    constraints_section(names);
}

/// Cites the rows of the batch model, then one row per succinct family. It records names for
/// `Tests/Protocol/Catalogue.lean` and does not render `CATALOGUE.md`.
fn ledger_section(names: &mut Names) {
    cite_rows(names, &MODEL_ROWS);
    for family in Family::ALL {
        names.cite(family.lean());
        names.cite_all(family.theorems());
    }
}

/// Cites the rows of the tables, the bytecode, the constraint entries and the lane relation. It
/// records names for `Tests/Protocol/Catalogue.lean` and does not render `CATALOGUE.md`.
fn constraints_section(names: &mut Names) {
    cite_rows(names, &TABLE_ROWS);
}

fn cite_rows(names: &mut Names, rows: &[Row]) {
    for row in rows {
        names.cite_all(row.lean);
        names.cite_all(row.proved);
    }
}

/// One item of the Lean model.
struct Row {
    /// The declarations that state the item.
    lean: &'static [&'static str],
    /// The files whose checks keep the item in agreement with Rust.
    checked: &'static [&'static str],
    /// The theorems proved about the item.
    proved: &'static [&'static str],
}

/// The comparison of the succinct families with Rust.
const SUCCINCT_TESTS: &str = "Tests/Protocol/Succinct.lean";

/// The ids, the batches and the claim flow.
const MODEL_ROWS: [Row; 5] = [
    // The id enums.
    Row {
        lean: &[
            "RelationId",
            "PolynomialId",
            "OpeningId",
            "DerivedId",
            "ChallengeId",
            "checkCtorTags",
        ],
        checked: &[
            "Protocol/Catalogue/Ids.lean",
            "crates/binary-jolt-lean-gen/src/protocol/catalogue.rs",
            "crates/binary-jolt-lean-gen/tests/current.rs",
        ],
        proved: &["basePath_length"],
    },
    // The base-path classification of the polynomial ids.
    Row {
        lean: &[
            "basePath",
            "CommittedPolynomial.basePathTags",
            "VirtualPolynomial.basePathTags",
            "StaticPolynomial.basePathTags",
        ],
        checked: &[
            "Tests/Protocol/Batches.lean",
            "crates/binary-jolt-lean-gen/src/protocol/ids.rs",
        ],
        proved: &[],
    },
    // Batch order, rounds, degree caps and member windows.
    Row {
        lean: &["batches", "Batch", "Member"],
        checked: &[
            "Tests/Protocol/Batches.lean",
            "crates/binary-jolt-lean-gen/src/protocol/batches.rs",
            "crates/binary-jolt-lean-gen/src/protocol/windows.rs",
        ],
        proved: &[
            "Batches.relations_batches",
            "Batches.rounds_spartanOuter",
            "Batches.rounds_memoryRead",
            "Batches.windows_memoryRead",
            "Batches.rounds_reduceCycles",
            "Batches.windows_reduceCycles",
            "Batches.batches_fit",
            "Batches.batches_tail",
        ],
    },
    // Member claim expressions and aliases.
    Row {
        lean: &["Expr.eval", "batches"],
        checked: &[
            "Tests/Protocol/Batches.lean",
            "Tests/Protocol/Expected.lean",
            "Tests/Protocol/Expr.lean",
        ],
        proved: &[],
    },
    // The claim flow: edges and the five classes of openings.
    Row {
        lean: &[
            "Flow.edges",
            "Flow.externalInputs",
            "Flow.aliasedOutputs",
            "Flow.staticOpenings",
            "Flow.projectedOpenings",
            "Flow.committedOpenings",
        ],
        checked: &[
            "Tests/Protocol/Flow.lean",
            "Protocol/Catalogue/Flow.lean",
            "crates/binary-jolt-lean-gen/src/protocol/flow.rs",
        ],
        proved: &[],
    },
];

/// The tables, the bytecode, the constraint entries and the lane relation.
const TABLE_ROWS: [Row; 20] = [
    // The committed column map and chunk placement.
    Row {
        lean: &[
            "Layout.fixedColumns",
            "Layout.chunkStart",
            "Layout.chunkColumn",
            "Layout.usedColumns",
            "Layout.constraintChunks",
        ],
        checked: &["Tests/Protocol/Layout.lean"],
        proved: &[
            "Layout.fixed_columns_distinct",
            "Layout.chunkColumn_lt_width",
            "Layout.chunkColumn_injective",
        ],
    },
    // The chunk decoders of a committed row.
    Row {
        lean: &["Layout.ramIndex", "Layout.bytecodeIndex"],
        checked: &["Tests/Protocol/Layout.lean"],
        proved: &[],
    },
    // The committed tables.
    Row {
        lean: &["CommittedPolynomial.table"],
        checked: &["Protocol/Catalogue/Semantics.lean"],
        proved: &[],
    },
    // The virtual tables.
    Row {
        lean: &["VirtualPolynomial.table"],
        checked: &["Protocol/Catalogue/Semantics.lean"],
        proved: &[
            "Tables.bcRa_oneHot",
            "Tables.ramRa_oneHot",
            "Tables.regVal_succ",
        ],
    },
    // The static tables.
    Row {
        lean: &["StaticPolynomial.table"],
        checked: &["Protocol/Catalogue/Semantics.lean"],
        proved: &[],
    },
    // The packed bytecode sheet.
    Row {
        lean: &[
            "packedSheet",
            "RowsEncoded",
            "RowsEncoded.target",
            "EvalContext.encoded",
            "EvalContext.pcRange",
            "EvalContext.dims",
        ],
        checked: &[
            "Tests/Protocol/Bytecode.lean",
            "Tests/Protocol/BytecodeFolds.lean",
            "Protocol/Bytecode.lean",
            "Protocol/Catalogue/Semantics.lean",
            "crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs",
        ],
        proved: &[],
    },
    // The public bytecode folds.
    Row {
        lean: &["EvalContext.bytecodeFolds"],
        checked: &[
            "Tests/Protocol/BytecodeFolds.lean",
            "crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs",
        ],
        proved: &[],
    },
    // The checked final row.
    Row {
        lean: &["Tables.PublicRows.finalRow"],
        checked: &[
            "Tests/Protocol/Bytecode.lean",
            "Tests/Protocol/BytecodeFolds.lean",
            "crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs",
        ],
        proved: &["Tables.PublicRows.pc_finalRow"],
    },
    // `EqFinal` at the checked final row.
    Row {
        lean: &["BytecodeAddressDerived.value"],
        checked: &[
            "Tests/Protocol/BytecodeFolds.lean",
            "crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs",
        ],
        proved: &[],
    },
    // The public halt check at the final row.
    Row {
        lean: &["FinalRowHalts"],
        checked: &[
            "Tests/Protocol/BytecodeFolds.lean",
            "crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs",
        ],
        proved: &[],
    },
    // The derived values.
    Row {
        lean: &[
            "DerivedId.value",
            "DerivedId.modelled",
            "Guard.batchesModelled",
            "Guard.family",
        ],
        checked: &[
            "Protocol/Catalogue/Semantics.lean",
            "Protocol/Catalogue/Scope.lean",
            "Tests/Protocol/Batches.lean",
        ],
        proved: &["Guard.derivedChecks_layout"],
    },
    // The batching challenges.
    Row {
        lean: &["ChallengeId.value", "ChallengeId.modelled"],
        checked: &[
            "Protocol/Catalogue/Semantics.lean",
            "Protocol/Catalogue/Scope.lean",
        ],
        proved: &[],
    },
    // The arities and the point sizes of the succinct families.
    Row {
        lean: &[],
        checked: &[
            "crates/binary-jolt-lean-gen/src/protocol/opening_points.rs",
            "crates/binary-jolt-lean-gen/src/protocol/arity.rs",
            "crates/binary-jolt-lean-gen/src/protocol/succinct_uses.rs",
        ],
        proved: &[],
    },
    // The constraint entries.
    Row {
        lean: &["ConstraintEquations", "IdealTrace"],
        checked: &["Protocol/Constraints.lean"],
        proved: &[
            "chunksOneHot_iff_mirrorResidual",
            "ramWordSelected_ramIndex",
            "bytecodeRowSelected_bytecodeIndex",
            "registerReads_iff_oneHot",
            "pcSuccessor_holds",
            "initialMemory_holds",
            "laneWitness_placeholders",
        ],
    },
    // The batch grouping of the constraint entries.
    Row {
        lean: &["ConstraintEquations", "IdealTrace"],
        checked: &[
            "crates/binary-jolt-lean-gen/src/protocol/ledger.rs",
            "crates/binary-jolt-lean-gen/src/protocol/grouping.rs",
            "Tests/Protocol/Catalogue.lean",
        ],
        proved: &[],
    },
    // The lane router entries.
    Row {
        lean: &["Lane.routes", "Lane.entry"],
        checked: &["Tests/Lane.lean"],
        proved: &[],
    },
    // The lane lemma.
    Row {
        lean: &["Lane.Holds", "Lane.CycleRelation"],
        checked: &["Lane/Relation.lean"],
        proved: &["Lane.holds_witness_iff"],
    },
    // The recorded Lean names.
    Row {
        lean: &[],
        checked: &[
            "Tests/Protocol/Catalogue.lean",
            "crates/binary-jolt-lean-gen/src/protocol/lean_names.rs",
        ],
        proved: &[],
    },
    // The lane route tensors and the router column weights.
    Row {
        lean: &[
            "Routes.laneToggles",
            "Routes.canonical",
            "Routes.laneRoute",
            "EvalContext.laneWeight",
        ],
        checked: &[
            "Tests/Protocol/Routes.lean",
            "crates/binary-jolt-lean-gen/src/protocol/route_export.rs",
        ],
        proved: &[],
    },
    // The commitment premise, which the model assumes.
    Row {
        lean: &["BitsBoolean"],
        checked: &[],
        proved: &[],
    },
];

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::check_paths_under;

    // keep: (b) regression: the catalogue's path check rejected a missing generated file, so
    // the generator could not recreate `Tests/Protocol/Flow.lean` (review 2, finding 7)
    #[test]
    fn path_check_skips_generated_files_only() {
        let empty = std::env::temp_dir().join(format!("bjq-lean-gen-empty-{}", std::process::id()));
        assert!(!empty.exists(), "{} exists", empty.display());
        for (generated, _) in crate::generated() {
            let cited = generated
                .strip_prefix("BinaryJoltQed/")
                .filter(|path| Path::new(path).extension().is_some_and(|ext| ext == "lean"))
                .map_or_else(|| format!("BinaryJoltQed/{generated}"), str::to_owned);
            assert_eq!(
                check_paths_under(&empty, [cited.as_str()]),
                Ok(()),
                "{cited}"
            );
        }
        assert!(check_paths_under(&empty, ["Protocol/Catalogue/Flow.lean"]).is_err());
        assert!(check_paths_under(&empty, ["crates/binary-jolt-verifier/src/ids.rs"]).is_err());
    }
}
