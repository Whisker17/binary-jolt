//! The coverage and status manifest. Its text is independent of the requested stage and of
//! the mode, so `--check` compares it byte for byte with the committed file.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use binary_jolt_verifier::format::FORMAT_EPOCH;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::identity::{digest_hex, hex, Identity, Inventory};
use super::registry::{Constructor, Readiness, Registry};
use super::stage::{Check, Mode, Outcome, Stage};
use super::{CatalogueError, TOOLING_FEATURES};

pub const MANIFEST: &str =
    "crates/binary-jolt-planner/data/binary-jolt-verifier-data-manifest.json";
const SCHEMA: &str = "binary-jolt-verifier-data-manifest";
pub const FRESHNESS: &str = "manifest.freshness";

/// The design's factor-key families, the files that own their canonical constructors, and
/// the stage that first checks a generated recipe against them.
pub const FACTOR_FAMILIES: [(&str, Stage, &[&str]); 12] = [
    (
        "registration identity",
        Stage::Catalogue,
        &["crates/binary-jolt-verifier/src/admission/descriptor/rows.rs"],
    ),
    (
        "WHIR rows",
        Stage::Catalogue,
        &["crates/binary-jolt-verifier/src/whir/trace_johnson.rs"],
    ),
    (
        "native spare and route configuration",
        Stage::Routes,
        &[
            "crates/binary-jolt-arith/src/configuration.rs",
            "crates/binary-jolt-verifier/src/public/routes/builder.rs",
            "crates/binary-jolt-verifier/src/public/routes/template.rs",
        ],
    ),
    (
        "pointer layout",
        Stage::Structure,
        &["crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs"],
    ),
    (
        "arithmetic equation and read identity",
        Stage::Structure,
        &[
            "crates/binary-jolt-arith/src/integer/rv64m.rs",
            "crates/binary-jolt-verifier/src/bitz/plan/catalog.rs",
        ],
    ),
    (
        "class-part read map",
        Stage::Structure,
        &["crates/binary-jolt-verifier/src/bitz/plan/layout.rs"],
    ),
    (
        "ordinary leaf tensor sizing",
        Stage::Structure,
        &["crates/binary-jolt-verifier/src/bitz/leaves/compile.rs"],
    ),
    (
        "shared shifted tensor sizing",
        Stage::Structure,
        &["crates/binary-jolt-verifier/src/bitz/leaves/compile/shared.rs"],
    ),
    (
        "retained family recipe",
        Stage::Structure,
        &[
            "crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs",
            "crates/binary-jolt-verifier/src/stages/link/binary/descriptor/keccak.rs",
            "crates/binary-jolt-verifier/src/stages/link/keccak.rs",
        ],
    ),
    (
        "P5 candidate geometry",
        Stage::Structure,
        &[
            "crates/binary-jolt-verifier/src/bitz/plan/schedule.rs",
            "crates/binary-jolt-verifier/src/bitz/plan/schedule/generate.rs",
        ],
    ),
    (
        "auxiliary rate choice",
        Stage::Structure,
        &["crates/binary-jolt-verifier/src/bitz/plan/aux.rs"],
    ),
    (
        "placement, hosting and source composition",
        Stage::Structure,
        &[
            "crates/binary-jolt-verifier/src/hosting.rs",
            "crates/binary-jolt-verifier/src/bitz/front.rs",
        ],
    ),
];

/// The source files the manifest hashes, by owner: the catalogue tool itself, the canonical
/// descriptor constructors its identity sweep calls, and the entry points of the generators
/// it runs. Each file is the owner the catalogue calls, not its transitive source closure.
pub const SOURCES: [(&str, &[&str]); 3] = [
    (
        "catalogue",
        &[
            "crates/binary-jolt-planner/src/bin/gen_verifier_data.rs",
            "crates/binary-jolt-planner/src/catalogue/domains.rs",
            "crates/binary-jolt-planner/src/catalogue/entries.rs",
            "crates/binary-jolt-planner/src/catalogue/generators.rs",
            "crates/binary-jolt-planner/src/catalogue/identity.rs",
            "crates/binary-jolt-planner/src/catalogue/manifest.rs",
            "crates/binary-jolt-planner/src/catalogue/mod.rs",
            "crates/binary-jolt-planner/src/catalogue/registry.rs",
            "crates/binary-jolt-planner/src/catalogue/routes.rs",
            "crates/binary-jolt-planner/src/catalogue/stage.rs",
        ],
    ),
    (
        "descriptor constructors",
        &[
            "crates/binary-jolt-verifier/src/format.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/admission.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/codec.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/continuation/advice.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/domain.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/mod.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/production.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/rows.rs",
            "crates/binary-jolt-verifier/src/admission/descriptor/versions.rs",
        ],
    ),
    (
        "generators",
        &[
            "crates/binary-jolt-planner/src/certificate.rs",
            "crates/binary-jolt-planner/src/emit.rs",
            "crates/binary-jolt-planner/src/rust_table.rs",
            "crates/binary-jolt-planner/src/search.rs",
            "crates/binary-jolt-verifier/src/bitz/piop/weight/generate.rs",
            "crates/binary-jolt-verifier/src/bitz/plan/layout.rs",
            "crates/binary-jolt-verifier/src/bitz/plan/schedule/generate.rs",
            "crates/binary-jolt-verifier/src/public/routes/template.rs",
            "crates/binary-jolt-verifier/src/public/routes/template/generate.rs",
            "crates/binary-jolt-planner/src/sweeps.rs",
            "scripts/binary_jolt_sweeps.py",
            "scripts/binary_jolt_bitz_planner_vectors.py",
        ],
    ),
];

/// Every factor family names existing owner files.
pub fn factor_families(root: &Path) -> Result<Outcome, CatalogueError> {
    for (family, _, owners) in FACTOR_FAMILIES {
        if let Some(owner) = owners.iter().find(|owner| !root.join(owner).is_file()) {
            return Err(CatalogueError::Defect {
                family: "factor family",
                key: format!("{family}: owner `{owner}` is missing"),
            });
        }
    }
    Ok(Outcome::passed(format!(
        "{} factor families name their canonical owners; the registration identity, WHIR, \
         coefficient-plan generator and the lane route template freshness test \
         run now, the route \
         recipes are checked against the route builder (C), and the structural recipe checks \
         are deferred to D",
        FACTOR_FAMILIES.len()
    )))
}

fn sha256(root: &Path, path: &str) -> Result<String, CatalogueError> {
    let bytes = fs::read(root.join(path))
        .map_err(|error| CatalogueError::Manifest(format!("{path}: {error}")))?;
    Ok(hex(&Sha256::digest(bytes)))
}

fn identity(identity: &Identity) -> Value {
    let fields = identity.row.fields();
    json!({
        "digest": digest_hex(&identity.row),
        "continuation_scope": format!("{:?}", fields.continuation_scope),
        "configuration": fields.configuration.to_string(),
        "program_modes": fields.program_modes,
        "cases": identity.cases,
        "canonical_hex": hex(&identity.bytes),
    })
}

fn inventory_json(inventory: &Inventory) -> Value {
    json!({
        "constructor_cases": inventory.cases,
        "distinct_identities": inventory.identities.len(),
        "exact_rejections": inventory.rejections.len(),
        "legacy_context_without_descriptor": 1,
        "identities": inventory
            .identities
            .values()
            .map(identity)
            .collect::<Vec<_>>(),
        "rejections": inventory
            .rejections
            .iter()
            .map(|(case, error)| json!({ "case": case, "error": format!("{error:?}") }))
            .collect::<Vec<_>>(),
    })
}

fn registry_json(registry: &Registry) -> Vec<Value> {
    registry
        .entries
        .iter()
        .map(|entry| {
            json!({
                "id": entry.id,
                "group": entry.group.name(),
                "configuration": entry.configuration.to_string(),
                "descriptor": entry.constructor != Constructor::None,
                "readiness": match entry.readiness {
                    Readiness::None => "none",
                    Readiness::Scoped => "scoped",
                    Readiness::Production => "production",
                },
            })
        })
        .collect()
}

/// What the manifest records about one run.
pub struct Inputs<'a> {
    pub registry_path: &'a str,
    pub registry: &'a Registry,
    pub inventory: &'a Inventory,
    pub hash_suite: u16,
    pub count_space: &'a str,
    pub assets: &'a BTreeSet<String>,
    pub checks: &'a [Check],
}

/// The manifest's canonical text.
pub fn text(root: &Path, inputs: &Inputs<'_>) -> Result<String, CatalogueError> {
    let assets = inputs
        .assets
        .iter()
        .map(|path| Ok(json!({ "path": path, "sha256": sha256(root, path)? })))
        .collect::<Result<Vec<_>, CatalogueError>>()?;
    let sources = SOURCES
        .iter()
        .flat_map(|(owner, paths)| paths.iter().map(move |path| (*owner, *path)))
        .map(|(owner, path)| {
            Ok(json!({ "owner": owner, "path": path, "sha256": sha256(root, path)? }))
        })
        .collect::<Result<Vec<_>, CatalogueError>>()?;
    let statuses: Vec<Value> = inputs
        .checks
        .iter()
        .filter(|check| check.id != FRESHNESS)
        .map(|check| {
            json!({
                "check": check.id,
                "entry": check.entry,
                "stage": check.stage.name(),
                "status": check.status_name(),
            })
        })
        .collect();
    let manifest = json!({
        "schema": SCHEMA,
        "format_epoch": FORMAT_EPOCH,
        "tooling": { "features": TOOLING_FEATURES, "hash_suite": inputs.hash_suite },
        "stages": Stage::ALL.map(|stage| json!({
            "stage": stage.name(),
            "pr": stage.pr(),
            "implemented": stage.implemented(),
        })),
        "registry": {
            "path": inputs.registry_path,
            "sha256": sha256(root, inputs.registry_path)?,
            "entries": registry_json(inputs.registry),
        },
        "sources": sources,
        "assets": assets,
        "identity_inventory": inventory_json(inputs.inventory),
        "count_space": inputs.count_space,
        "factor_families": FACTOR_FAMILIES.map(|(family, stage, owners)| json!({
            "family": family,
            "first_checked": stage.name(),
            "owners": owners,
        })),
        "statuses": statuses,
    });
    Ok(render(&manifest, "") + "\n")
}

// Keep each catalogue record on one line so a changed identity, hash or
// status produces a single row in the diff.
fn render(value: &Value, indent: &str) -> String {
    let next = format!("{indent}  ");
    let (open, rows, close) = match value {
        Value::Object(fields) if !fields.is_empty() => {
            let rows = fields
                .iter()
                .map(|(key, value)| format!("{next}{}: {}", json!(key), render(value, &next)))
                .collect::<Vec<_>>();
            ('{', rows, '}')
        }
        Value::Array(items) if !items.is_empty() => {
            let rows = items.iter().map(|item| format!("{next}{item}")).collect();
            ('[', rows, ']')
        }
        _ => return value.to_string(),
    };
    format!("{open}\n{}\n{indent}{close}", rows.join(",\n"))
}

/// Compares the manifest with the committed file, or writes it.
pub fn freshness(root: &Path, mode: Mode, text: &str) -> Result<Outcome, CatalogueError> {
    let path = root.join(MANIFEST);
    match mode {
        Mode::Write => {
            let _ = super::write_changed(&path, text.as_bytes())
                .map_err(|error| CatalogueError::Manifest(format!("{MANIFEST}: {error}")))?;
            Ok(Outcome::passed(format!("wrote {MANIFEST}")))
        }
        Mode::Check => {
            if fs::read_to_string(&path).ok().as_deref() == Some(text) {
                Ok(Outcome::passed(format!("{MANIFEST} is fresh")))
            } else {
                Err(CatalogueError::Manifest(format!(
                    "{MANIFEST} is missing or stale; run with --stage catalogue --write"
                )))
            }
        }
    }
}
