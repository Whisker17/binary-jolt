//! The verifier-data catalogue: one staged check over the application registry, the
//! descriptor identity inventory and the existing protocol generators.
//!
//! Stages are cumulative (`catalogue` A through `images` F). This module implements the
//! catalogue and routes stages and reports every other check as deferred to the pull
//! request that owns it, so a stage passes only when everything it requires ran.

mod domains;
mod entries;
mod generators;
mod identity;
mod manifest;
mod registry;
mod routes;
mod stage;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use binary_jolt_verifier::admission::descriptor::RegistrationDescriptor;
use thiserror::Error;

use binary_jolt_verifier::bitz::{piop::weight_plans, plan::render_frontier};
use entries::PROTOCOL_DEFERRED;
pub(crate) use generators::command;
pub use generators::write_changed;
use generators::{FRONTIER, PLANS};
use manifest::{Inputs, FRESHNESS};
use registry::Registry;
use routes::Templates;
use stage::{Check, Outcome, Status};
pub use stage::{Mode, Report, Stage};

/// The tooling features this build enables; the report and manifest record them.
pub const TOOLING_FEATURES: [&str; 2] = [
    "binary-jolt-verifier/fixture-generation",
    "binary-jolt-verifier/test-utils",
];

pub const REGISTRY: &str = "crates/binary-jolt-planner/data/binary-jolt-programs.json";

/// Failure classes are distinct: a catalogue defect is never an ordinary admission
/// rejection or an unavailable schedule, and a generator failure is neither.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CatalogueError {
    #[error(
        "unknown stage `{0}`; expected catalogue, manifests, routes, structure, decode or images"
    )]
    UnknownStage(String),
    #[error("registry: {0}")]
    Registry(String),
    /// An admitted constructor output is absent or malformed.
    #[error("catalogue defect in {family}: {key}")]
    Defect { family: &'static str, key: String },
    /// A descriptor failed its admission or production readiness check.
    #[error("admission: {0}")]
    Admission(String),
    #[error("generator {owner}: {message}")]
    Generator { owner: String, message: String },
    #[error("manifest: {0}")]
    Manifest(String),
}

pub struct Options {
    pub root: PathBuf,
    pub registry: PathBuf,
    /// The requested stage, or `None` for the full workflow.
    pub stage: Option<Stage>,
    pub mode: Mode,
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned()
}

fn load_registry(root: &Path, path: &Path) -> Result<Registry, CatalogueError> {
    let text = fs::read_to_string(path)
        .map_err(|error| CatalogueError::Registry(format!("{}: {error}", path.display())))?;
    Registry::parse(&text, root)
}

struct Generators {
    checks: Vec<Check>,
    assets: BTreeSet<String>,
}

fn run_generators(root: &Path, mode: Mode) -> Generators {
    let runs = [
        (
            "assets.whir_johnson",
            Stage::Catalogue,
            generators::whir(root, mode),
        ),
        (
            "assets.coefficient_plans",
            Stage::Catalogue,
            generators::source(root, mode, PLANS, weight_plans()),
        ),
        (
            "assets.schedule_frontier",
            Stage::Catalogue,
            generators::source(root, mode, FRONTIER, render_frontier()),
        ),
        (
            "assets.planner_vectors",
            Stage::Catalogue,
            generators::planner_vectors(root, mode),
        ),
        (
            "routes.symbolic_factors",
            Stage::Routes,
            generators::lane_routes(root),
        ),
    ];
    let mut assets = BTreeSet::new();
    let checks = runs
        .into_iter()
        .map(|(id, stage, result)| {
            let outcome = result.map(|generated| {
                assets.extend(generated.assets);
                generated.outcome
            });
            Check::ran(id, None, stage, outcome)
        })
        .collect();
    Generators { checks, assets }
}

/// Runs every check of the catalogue and routes stages and reports every other one as
/// deferred.
pub fn run(options: &Options) -> Report {
    let root = options.root.as_path();
    let mut checks = Vec::new();
    let registry = load_registry(root, &options.registry);
    checks.push(Check::active(
        "registry.schema",
        None,
        registry.as_ref().map_err(Clone::clone).map(|registry| {
            Outcome::passed(format!(
                "{} entries with unique ids cover all six groups; no entry names a proof or \
                 count selector",
                registry.entries.len()
            ))
        }),
    ));
    let inventory = identity::sweep();
    let hash_suite = inventory
        .as_ref()
        .map_err(Clone::clone)
        .and_then(identity::Inventory::hash_suite);
    checks.push(Check::active(
        "identity.inventory",
        None,
        inventory
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|inventory| {
                Ok(Outcome::passed(format!(
                    "{} public constructor calls under hash suite {} give {} distinct identities \
                 and {} exact rejections, plus the legacy context without a descriptor",
                    inventory.cases,
                    hash_suite.clone()?,
                    inventory.identities.len(),
                    inventory.rejections.len()
                )))
            }),
    ));
    checks.push(Check::active(
        "identity.private_constructors",
        None,
        inventory
            .as_ref()
            .map_err(Clone::clone)
            .and_then(identity::private_constructors),
    ));
    checks.push(Check::active(
        "identity.scope",
        None,
        inventory
            .as_ref()
            .map_err(Clone::clone)
            .and_then(identity::scope_outcome),
    ));
    let production = domains::production();
    checks.extend(production_checks(&production));
    checks.push(Check::active(
        "catalogue.factor_families",
        None,
        manifest::factor_families(root),
    ));
    let generated = run_generators(root, options.mode);
    checks.extend(generated.checks);
    if let Ok(registry) = &registry {
        let mut templates = Templates::default();
        for entry in &registry.entries {
            checks.extend(entries::checks(
                entry,
                inventory.as_ref().ok(),
                &mut templates,
            ));
        }
    }
    checks.push(Check::ran(
        "routes.generated_lane_routes",
        None,
        Stage::Routes,
        routes::generated_lane_routes(root),
    ));
    checks.extend(
        PROTOCOL_DEFERRED.map(|(id, stage, reason)| Check::deferred(id, None, stage, reason)),
    );
    let freshness = match (&registry, &inventory, &hash_suite, &production) {
        (Ok(registry), Ok(inventory), Ok(hash_suite), Ok(production)) => {
            let count_space = domains::count_space(production)
                .map(|outcome| outcome.reason)
                .unwrap_or_default();
            let mut assets = generated.assets;
            let registry_path = relative(root, &options.registry);
            let _ = assets.insert(registry_path.clone());
            manifest::text(
                root,
                &Inputs {
                    registry_path: &registry_path,
                    registry,
                    inventory,
                    hash_suite: *hash_suite,
                    count_space: &count_space,
                    assets: &assets,
                    checks: &checks,
                },
            )
            .and_then(|text| record(root, options.mode, &checks, &text))
        }
        _ => Err(CatalogueError::Manifest(
            "not built: the registry, identity inventory or production domains failed".to_owned(),
        )),
    };
    checks.push(Check::active(FRESHNESS, None, freshness));
    Report {
        requested: options.stage.unwrap_or(Stage::Images),
        qualified: options.stage.is_some(),
        mode: options.mode,
        hash_suite: hash_suite.ok(),
        checks,
    }
}

/// Writes or compares the manifest; write mode refuses while any check failed.
fn record(
    root: &Path,
    mode: Mode,
    checks: &[Check],
    text: &str,
) -> Result<Outcome, CatalogueError> {
    if mode == Mode::Write && checks.iter().any(|check| check.status == Status::Failed) {
        Err(CatalogueError::Manifest(
            "not written: an active check failed".to_owned(),
        ))
    } else {
        manifest::freshness(root, mode, text)
    }
}

fn production_checks(production: &Result<RegistrationDescriptor, CatalogueError>) -> Vec<Check> {
    let row = match production {
        Ok(row) => row,
        Err(error) => {
            return vec![Check::active(
                "domains.production_nonvacuous",
                None,
                Err(error.clone()),
            )]
        }
    };
    let fields = row.fields();
    let mode = identity::mode_name(fields.program_modes);
    let name = format!("{}/{mode}", fields.configuration);
    let subject = format!("descriptor:{name}");
    vec![
        Check::active(
            "domains.production_nonvacuous",
            None,
            Ok(Outcome::passed(format!(
                "1 production row ({name}) has nonempty structural domains"
            ))),
        ),
        Check::active(
            "domains.production_structure",
            Some(&subject),
            Ok(Outcome::passed(
                "every size axis and record domain admits an exponent; fields and canonical \
                 bytes rebuild the row",
            )),
        ),
        Check::active(
            "admission.production_policy",
            Some(&subject),
            identity::check_admission(row),
        ),
        Check::active("domains.count_space", None, domains::count_space(row)),
    ]
}
