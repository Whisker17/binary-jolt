//! Per-entry checks, and the checks later stages own. Every check visits every registry
//! entry: an unimplemented one is reported as deferred, never omitted.

use std::fmt::Display;

use binary_jolt_verifier::admission::descriptor::{rows, DomainError, RegistrationDescriptor};

use super::identity::{self, digest_hex, Inventory};
use super::registry::{BuildKind, Constructor, Entry, Route};
use super::routes::Templates;
use super::stage::{Check, Outcome, Stage};
use super::CatalogueError;

/// Checks later stages add for each registry entry.
const ENTRY_DEFERRED: [(&str, Stage, &str); 4] = [
    (
        "manifests.provenance",
        Stage::Manifests,
        "a build record bound to the ELF hash, configuration and ABI provenance, and the \
         program and key manifest from the host manifest adapter",
    ),
    (
        "structure.recipes",
        Stage::Structure,
        "arithmetic, pointer, sizing, hosting and candidate contracts for this entry's \
         structural factors",
    ),
    (
        "decode.instantiation",
        Stage::Decode,
        "every decode entry point this entry uses shares the single checked instantiator, \
         with no cache-miss compiler",
    ),
    (
        "images.build",
        Stage::Images,
        "ELF and key build, per-image fit and cold native and guest validation",
    ),
];

/// Protocol-wide checks later stages add, including the current proof-dependent builders
/// their owners remove.
pub const PROTOCOL_DEFERRED: [(&str, Stage, &str); 5] = [
    (
        "structure.factor_recipes",
        Stage::Structure,
        "pointer layout, arithmetic identity, class-part, leaf and shared tensor, retained \
         family, P5 candidate and auxiliary-rate recipes checked against their canonical \
         constructors over every finite factor key",
    ),
    (
        "structure.summary_transitions",
        Stage::Structure,
        "the structural-summary interpreter and its inductive invariant; at each lookup an \
         absent or malformed admitted key is CatalogueDefect, distinct from ordinary \
         rejection and NoFeasibleSchedule",
    ),
    (
        "decode.shared_instantiation",
        Stage::Decode,
        "owned, borrowed, advised and bigint entry points share one instantiation and \
         preserve their rejection classes",
    ),
    (
        "decode.generated_entries",
        Stage::Decode,
        "proof-dependent builders: GeneratedIntegerEntry, \
         per-proof factories, PinnedIntegerShape and the bigint exact-shape placement cache",
    ),
    (
        "images.proof_independent_builds",
        Stage::Images,
        "no proof, request or count-driven image builder or build environment variable; \
         universal maintained, P and U images",
    ),
];

fn admission(entry: &Entry, message: impl Display) -> CatalogueError {
    CatalogueError::Admission(format!(
        "{:?} constructor for {}: {message}",
        entry.constructor, entry.configuration
    ))
}

/// Builds the entry's descriptor through its declared constructor.
pub fn descriptor(entry: &Entry) -> Result<Option<RegistrationDescriptor>, CatalogueError> {
    let configuration = entry.configuration;
    let mode = entry.mode.unwrap_or_default();
    let row = match entry.constructor {
        Constructor::None => return Ok(None),
        Constructor::Fixture => rows::fixture(configuration, mode),
        Constructor::Named("union-benchmark") => rows::union_benchmark(),
        Constructor::Named(name) => rows::named(name, configuration, mode),
        Constructor::Production if mode == 2 => rows::scoped_eth_block(configuration),
        Constructor::Production => Err(DomainError::NotAdmitted),
    }
    .map_err(|error| admission(entry, format!("{error:?}")))?;
    let fields = row.fields();
    if fields.configuration != configuration {
        return Err(admission(
            entry,
            format!("builds a {} row", fields.configuration),
        ));
    }
    if fields.program_modes != mode {
        return Err(admission(
            entry,
            format!("builds a row for program mode {}", fields.program_modes),
        ));
    }
    Ok(Some(row))
}

fn scope(
    entry: &Entry,
    row: Option<&RegistrationDescriptor>,
    inventory: Option<&Inventory>,
) -> Result<Outcome, CatalogueError> {
    let Some(row) = row else {
        return Ok(Outcome::passed(
            "no descriptor: the entry's routes run without registration",
        ));
    };
    let inventory = inventory.ok_or_else(|| {
        CatalogueError::Admission("the identity inventory is unavailable".to_owned())
    })?;
    let case = inventory
        .identities
        .get(&row.digest().0)
        .map(|identity| identity.cases[0].as_str())
        .ok_or_else(|| CatalogueError::Defect {
            family: "registration identity",
            key: format!(
                "{}: the entry's row {} is not in the identity inventory",
                entry.id,
                digest_hex(row)
            ),
        })?;
    Ok(Outcome::passed(format!(
        "digest {} ({case}) is in the constructor inventory",
        digest_hex(row)
    )))
}

fn policy_outcome(row: Option<&RegistrationDescriptor>) -> Result<Outcome, CatalogueError> {
    match row {
        None => Ok(Outcome::passed("the entry has no descriptor")),
        Some(row) => identity::check_admission(row),
    }
}

fn route_name(route: Route) -> &'static str {
    match route {
        Route::Native => "native",
        Route::StagedM => "staged-m",
        Route::Xbigint => "xbigint",
        Route::Advised => "advised",
        Route::Continuation => "continuation",
    }
}

/// Every check of one registry entry, deferred ones included.
pub fn checks(
    entry: &Entry,
    inventory: Option<&Inventory>,
    templates: &mut Templates,
) -> Vec<Check> {
    let id = Some(entry.id.as_str());
    let routes: Vec<&str> = entry
        .routes
        .iter()
        .map(|route| route_name(*route))
        .collect();
    let mut checks = vec![Check::active(
        "registry.entry",
        id,
        Ok(Outcome::passed(format!(
            "{} ({}): source, build target, memory policy and {} fixtures exist; routes [{}] \
             agree with {}",
            entry.group.name(),
            match entry.build.kind {
                BuildKind::Script => "script build",
                BuildKind::Prebuilt => "prebuilt ELF",
                BuildKind::Generator => "generated program",
                BuildKind::Pinned => "pinned fixture",
            },
            entry.fixtures.len(),
            routes.join(", "),
            entry.configuration
        ))),
    )];
    match descriptor(entry) {
        Ok(row) => {
            checks.push(Check::active(
                "admission.scope",
                id,
                scope(entry, row.as_ref(), inventory),
            ));
            checks.push(Check::active(
                "admission.policy",
                id,
                policy_outcome(row.as_ref()),
            ));
        }
        Err(error) => {
            checks.push(Check::active("admission.scope", id, Err(error.clone())));
            checks.push(Check::active("admission.policy", id, Err(error)));
        }
    }
    checks.push(Check::ran(
        "routes.templates",
        id,
        Stage::Routes,
        templates.outcome(entry.configuration),
    ));
    checks.extend(
        ENTRY_DEFERRED.map(|(check, stage, reason)| Check::deferred(check, id, stage, reason)),
    );
    checks
}
