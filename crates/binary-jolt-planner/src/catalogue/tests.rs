#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test fixtures must build and mismatches must report the observed error"
)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::admission::DescriptorPolicy;
use serde_json::{json, Value};

use super::domains::{magnitude, simplex_size};
use super::entries;
use super::generators::{
    command, lane_route_freshness, LANE_ROUTES_COMMAND, LANE_ROUTES_FRESH, WRITE_SWITCHES,
};
use super::identity::{self, Identity, Inventory};
use super::manifest::{MANIFEST, SOURCES};
use super::registry::{Constructor, Entry, Group, Registry};
use super::routes::{generated_lane_routes, Templates, REMOVED_INPUTS};
use super::stage::{Check, Mode, Outcome, Report, Stage, Status};
use super::{record, CatalogueError, REGISTRY};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn entry(id: &str, group: &str) -> Value {
    json!({
        "id": id,
        "group": group,
        "source": "Cargo.toml",
        "build": { "kind": "prebuilt", "path": "Cargo.toml" },
        "configuration": "rv64im",
        "memory_policy": "Cargo.toml",
        "routes": ["staged-m"],
        "admission": { "constructor": "benchmark", "mode": "committed" },
        "certification": "scoped",
        "fixtures": [],
    })
}

fn registry(entries: Vec<Value>) -> Result<Registry, CatalogueError> {
    let document = json!({ "schema": "binary-jolt-programs", "entries": entries });
    Registry::parse(&document.to_string(), &root())
}

fn complete_registry() -> Vec<Value> {
    Group::ALL
        .iter()
        .map(|group| entry(group.name(), group.name()))
        .collect()
}

fn rejects(entries: Vec<Value>, message: &str) {
    match registry(entries) {
        Err(CatalogueError::Registry(text)) => {
            assert!(text.contains(message), "`{text}` lacks `{message}`");
        }
        other => panic!("expected a registry error containing `{message}`, got {other:?}"),
    }
}

#[test]
fn registry_accepts_one_entry_per_group() {
    assert_eq!(registry(complete_registry()).unwrap().entries.len(), 6);
}

#[test]
fn registry_rejects_selectors_unknown_fields_and_missing_groups() {
    let mut entries = complete_registry();
    entries[0]["log_t"] = json!(24);
    rejects(entries, "proof or count selector");

    let mut entries = complete_registry();
    entries[0]["admission"]["counts"] = json!([1, 2]);
    rejects(entries, "proof or count selector");

    let mut entries = complete_registry();
    entries[0]["owner"] = json!("someone");
    rejects(entries, "unknown field `owner`");

    let mut entries = complete_registry();
    let _ = entries.pop();
    rejects(entries, "group `toy-benchmark` has no entry");

    let mut entries = complete_registry();
    entries[1]["id"] = entries[0]["id"].clone();
    rejects(entries, "duplicate entry id");
}

#[test]
fn registry_rejects_missing_targets_and_inconsistent_routes() {
    let mut entries = complete_registry();
    entries[0]["source"] = json!("no/such/file.rs");
    rejects(entries, "`no/such/file.rs` is not a file");

    let mut entries = complete_registry();
    entries[0]["routes"] = json!(["xbigint"]);
    rejects(entries, "the Xbigint route needs Xbigint");

    let mut entries = complete_registry();
    entries[0]["configuration"] = json!("rv64im_xbigint");
    rejects(entries, "the Xbigint configuration needs the Xbigint route");

    let mut entries = complete_registry();
    entries[0]["configuration"] = json!("rv64i");
    rejects(entries, "the staged M route needs M");

    let mut entries = complete_registry();
    entries[0]["routes"] = json!(["native"]);
    rejects(entries, "the native route has no descriptor");

    let mut entries = complete_registry();
    entries[0]["certification"] = json!("production");
    rejects(entries, "production readiness exactly matches");

    let mut entries = complete_registry();
    entries[0]["configuration"] = json!("rv64im_xunknown");
    rejects(entries, "unknown configuration");
}

#[test]
fn unknown_stages_fail_and_known_stages_round_trip() {
    for stage in Stage::ALL {
        assert_eq!(stage.name().parse::<Stage>(), Ok(stage));
    }
    assert_eq!(
        "everything".parse::<Stage>(),
        Err(CatalogueError::UnknownStage("everything".to_owned()))
    );
}

fn report(stage: Option<Stage>, checks: Vec<Check>) -> Report {
    Report {
        requested: stage.unwrap_or(Stage::Images),
        qualified: stage.is_some(),
        mode: Mode::Check,
        hash_suite: None,
        checks,
    }
}

fn deferred(stage: Stage) -> Check {
    Check::deferred("later", None, stage, "not yet")
}

#[test]
fn a_stage_passes_only_when_every_required_check_ran() {
    let passed = || Check::active("now", None, Ok(Outcome::passed("ran")));
    let catalogue = report(
        Some(Stage::Catalogue),
        vec![passed(), deferred(Stage::Manifests)],
    );
    assert!(catalogue.complete());
    assert!(catalogue.summary().contains("full workflow incomplete"));

    let manifests = report(
        Some(Stage::Manifests),
        vec![passed(), deferred(Stage::Manifests)],
    );
    assert!(!manifests.complete());

    let full = report(None, vec![passed(), deferred(Stage::Images)]);
    assert!(!full.complete());
    assert!(full.summary().starts_with("full workflow (A-F)"));

    let failed = report(
        Some(Stage::Catalogue),
        vec![Check::active(
            "now",
            None,
            Err(CatalogueError::Manifest("stale".to_owned())),
        )],
    );
    assert!(!failed.complete());
    assert_eq!(deferred(Stage::Routes).status_name(), "deferred_until_C");
}

// keep: (b) the sweep must include every row of the verifier's table
#[test]
fn the_sweep_reaches_every_design_constructor_case() {
    let mut inventory = identity::sweep().unwrap();
    assert_eq!(
        identity::private_constructors(&inventory).unwrap().status,
        Status::Passed
    );
    assert_eq!(
        identity::scope_outcome(&inventory).unwrap().status,
        Status::Passed
    );

    let union_row = rows::union_benchmark().unwrap();
    let missing_row = inventory.identities.remove(&union_row.digest().0).unwrap();
    inventory.cases -= missing_row.cases.len();
    assert!(matches!(
        identity::private_constructors(&inventory),
        Err(CatalogueError::Defect { .. })
    ));
}

#[test]
fn aliases_intern_by_bytes_and_rejections_are_not_defects() {
    let configuration = super::registry::configuration("rv64im").unwrap();
    let row = rows::benchmark(configuration, 2).unwrap();
    let mut inventory = Inventory::default();
    inventory.record("a".to_owned(), Ok(row.clone())).unwrap();
    inventory.record("b".to_owned(), Ok(row.clone())).unwrap();
    inventory
        .record("c".to_owned(), rows::benchmark(configuration, 3))
        .unwrap();
    assert_eq!(inventory.cases, 3);
    assert_eq!(inventory.identities.len(), 1);
    assert_eq!(inventory.rejections.len(), 1);

    let mut tampered = Inventory::default();
    let mut bytes = row.encode();
    bytes.push(0);
    let _ = tampered.identities.insert(
        row.digest().0,
        Identity {
            row: row.clone(),
            bytes,
            cases: vec!["earlier".to_owned()],
        },
    );
    assert!(matches!(
        tampered.record("later".to_owned(), Ok(row)),
        Err(CatalogueError::Defect { .. })
    ));
}

// keep: (e) release admits the block and fixtures while unlisted shapes need opt-in
#[test]
fn policy_checks_the_block_and_fixture_admissions() {
    let row = super::domains::production().unwrap();
    let block = identity::check_admission(&row).unwrap();
    assert_eq!(block.status, Status::Passed);
    assert_eq!(block.reason, "release resolves the admitted digest");
    let benchmark = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let outcome = identity::check_admission(&benchmark).unwrap();
    assert_eq!(
        outcome.reason.contains("opt-in"),
        DescriptorPolicy::release()
            .admit(&benchmark.encode())
            .is_err()
    );

    let configuration = super::registry::configuration("rv64im").unwrap();
    let fixture = rows::fixture(configuration, 1).unwrap();
    let ordinary = identity::check_admission(&fixture).unwrap();
    assert_eq!(ordinary.status, Status::Passed);
    assert_eq!(ordinary.reason, "release resolves the admitted digest");
}

#[test]
fn count_space_matches_enumeration_and_the_design_estimate() {
    let brute = (0..=5_u64)
        .flat_map(|a| (0..=5_u64).map(move |b| a + b))
        .filter(|sum| *sum <= 5)
        .count();
    assert_eq!(simplex_size(5, 2), brute.into());
    assert_eq!(
        magnitude(&simplex_size(1 << 23, 13)),
        ("1.636e80".to_owned(), "2^266.46".to_owned())
    );
}

fn registry_entry(id: &str) -> Entry {
    let root = root();
    let text = fs::read_to_string(root.join(REGISTRY)).unwrap();
    Registry::parse(&text, &root)
        .unwrap()
        .entries
        .into_iter()
        .find(|entry| entry.id == id)
        .unwrap()
}

fn admission_statuses(entry: &Entry, inventory: &Inventory) -> Vec<(&'static str, Status)> {
    entries::checks(entry, Some(inventory), &mut Templates::default())
        .into_iter()
        .filter(|check| check.id.starts_with("admission."))
        .map(|check| (check.id, check.status))
        .collect()
}

#[test]
fn the_block_benchmark_is_checked_under_its_proving_admission() {
    let inventory = identity::sweep().unwrap();
    let block = registry_entry("ethblock-rv64im-zicclsm-xkeccak");
    let row = entries::descriptor(&block).unwrap().unwrap();
    assert_eq!(block.constructor, Constructor::Named("benchmark"));
    assert_eq!(row, rows::benchmark(block.configuration, 2).unwrap());
    assert!(!row.uses_joint_continuation_budget());
    assert_eq!(
        admission_statuses(&block, &inventory),
        [
            ("admission.scope", Status::Passed),
            ("admission.policy", Status::Passed)
        ]
    );

    let production =
        registry_entry("ethblock-rv64im-zicclsm-zbc-xgf128-xkeccak-xbigint-production");
    assert_eq!(
        production.configuration,
        Configuration::ALL_ON.with(Addon::Xbigint)
    );
    assert_eq!(production.mode, Some(2));
    assert_eq!(
        admission_statuses(&production, &inventory),
        [
            ("admission.scope", Status::Passed),
            ("admission.policy", Status::Passed)
        ]
    );
}

// keep: (a) the default recursion node registers its own admitted row
#[test]
fn the_node_is_checked_under_its_own_row() {
    let inventory = identity::sweep().unwrap();
    let mut entry = registry_entry("continuation-node");
    let row = entries::descriptor(&entry).unwrap().unwrap();
    assert_eq!(entry.constructor, Constructor::Named("node"));
    assert_eq!(row, rows::node().unwrap());
    let union = rows::union_benchmark().unwrap();
    let legacy = union.fields().configuration;
    assert_ne!(row, rows::group_benchmark(legacy).unwrap());
    assert_ne!(row, union);
    assert_ne!(row, rows::advice_fixture(legacy).unwrap());
    assert_eq!(
        admission_statuses(&entry, &inventory),
        [
            ("admission.scope", Status::Passed),
            ("admission.policy", Status::Passed)
        ]
    );
    let configuration = entry.configuration;
    entry.configuration = Configuration::RV64I;
    assert!(matches!(
        entries::descriptor(&entry),
        Err(CatalogueError::Admission(_))
    ));
    entry.configuration = configuration;
    entry.mode = Some(1);
    assert!(matches!(
        entries::descriptor(&entry),
        Err(CatalogueError::Admission(_))
    ));
}

#[test]
fn generator_subprocesses_set_only_the_selected_write_switch() {
    let root = root();
    let program = OsString::from("true");
    let switches = |write| -> BTreeMap<String, Option<String>> {
        command(&root, &program, &[], write)
            .get_envs()
            .map(|(name, value)| {
                (
                    name.to_string_lossy().into_owned(),
                    value.map(|value| value.to_string_lossy().into_owned()),
                )
            })
            .collect()
    };
    let removed = WRITE_SWITCHES.map(|name| (name.to_owned(), None));
    assert_eq!(switches(None), BTreeMap::from(removed.clone()));
    let mut selected = BTreeMap::from(removed);
    let _ = selected.insert(WRITE_SWITCHES[0].to_owned(), Some("1".to_owned()));
    assert_eq!(switches(Some(WRITE_SWITCHES[0])), selected);
}

#[test]
fn the_source_inventory_lists_every_catalogue_module() {
    let directory = root().join("crates/binary-jolt-planner/src/catalogue");
    let listed = SOURCES[0].1;
    for file in fs::read_dir(&directory).unwrap() {
        let name = file.unwrap().file_name().into_string().unwrap();
        let path = format!("crates/binary-jolt-planner/src/catalogue/{name}");
        assert!(
            name == "tests.rs" || listed.contains(&path.as_str()),
            "{path} is not in the manifest's source inventory"
        );
    }
}

#[test]
fn every_entry_checks_its_substituted_lane_routes() {
    let entry = registry_entry("ethblock-rv64im-zicclsm-xkeccak");
    let checks = entries::checks(&entry, None, &mut Templates::default());
    let templates = checks
        .iter()
        .find(|check| check.id == "routes.templates")
        .unwrap();
    assert_eq!(
        (
            templates.stage,
            templates.status,
            templates.entry.as_deref()
        ),
        (Stage::Routes, Status::Passed, Some(entry.id.as_str())),
        "{}",
        templates.reason
    );
    assert!(Stage::Routes.implemented());
}

#[test]
fn a_stale_lane_template_names_its_writer_and_blocks_the_manifest() {
    let mut ran = Vec::new();
    let stale = lane_route_freshness(|test| {
        ran.push(test.to_owned());
        Err(CatalogueError::Generator {
            owner: test.to_owned(),
            message: "lane_routes.bin is stale".to_owned(),
        })
    });
    assert_eq!(ran, [LANE_ROUTES_FRESH]);
    let check = Check::ran(
        "routes.symbolic_factors",
        None,
        Stage::Routes,
        stale.map(|generated| generated.outcome),
    );
    assert_eq!(check.status, Status::Failed);
    assert!(
        check.reason.contains(LANE_ROUTES_COMMAND),
        "{}",
        check.reason
    );

    let scratch = std::env::temp_dir().join(format!("catalogue-stale-{}", std::process::id()));
    fs::create_dir_all(scratch.join(MANIFEST).parent().unwrap()).unwrap();
    let written = record(&scratch, Mode::Write, &[check], "{}").map(|outcome| outcome.reason);
    let exists = scratch.join(MANIFEST).exists();
    fs::remove_dir_all(&scratch).unwrap();
    assert_eq!(
        written,
        Err(CatalogueError::Manifest(
            "not written: an active check failed".to_owned()
        ))
    );
    assert!(!exists);
}

#[test]
fn a_source_naming_a_removed_lane_route_input_fails() {
    assert_eq!(
        generated_lane_routes(&root()).map(|outcome| outcome.status),
        Ok(Status::Passed)
    );
    let scratch = std::env::temp_dir().join(format!("catalogue-routes-{}", std::process::id()));
    let (directories, names) = REMOVED_INPUTS;
    for directory in directories {
        fs::create_dir_all(scratch.join(directory)).unwrap();
    }
    let planted = scratch.join(directories[1]).join("build.rs");
    fs::write(&planted, format!("let routes = env!(\"{}\");", names[2])).unwrap();
    let outcome = generated_lane_routes(&scratch);
    fs::remove_dir_all(&scratch).unwrap();
    match outcome {
        Err(CatalogueError::Defect { key, .. }) => assert!(key.contains(names[2]), "{key}"),
        other => panic!(
            "expected a defect naming {}, got {:?}",
            names[2],
            other.map(|o| o.reason)
        ),
    }
}
