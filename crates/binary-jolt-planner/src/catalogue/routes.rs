//! Row C's route checks: each registry entry's substituted lane routes, and the absence of
//! the proof-dependent lane-route inputs the templates replaced. The template asset's
//! freshness runs through its generator test (`generators::lane_routes`).

use std::collections::BTreeMap;
use std::fs;
use std::io::Error;
use std::path::Path;

use binary_jolt_arith::Configuration;
use binary_jolt_verifier::public::routes::{
    check_lane_template, lane_template_layouts, LaneTemplateCheck,
};

use super::stage::Outcome;
use super::CatalogueError;

/// The sources the removed lane-route inputs lived in, and the names they went by: the
/// verifier's per-layout route source and pinned runs, the guest build's companion
/// variable and the census tool's route generator.
pub const REMOVED_INPUTS: (&[&str], &[&str]) = (
    &[
        "crates/binary-jolt-verifier/src",
        "crates/binary-jolt-keccak/rv-census",
        "crates/binary-jolt-prover/examples",
    ],
    &[
        "LaneRouteSource",
        "PinnedLaneRoutes",
        "BINARY_JOLT_RECURSION_EXPECTED_ROUTES",
        "generate-recursion-routes",
    ],
);

fn defect(key: String) -> CatalogueError {
    CatalogueError::Defect {
        family: "native spare and route configuration",
        key,
    }
}

/// `(layouts that agree, layouts both reject)` per configuration, computed once.
#[derive(Default)]
pub struct Templates {
    sweeps: BTreeMap<u16, Result<(usize, usize), CatalogueError>>,
}

impl Templates {
    /// Compares the substituted template with the route builder over the configuration's
    /// boundary layouts.
    pub fn outcome(&mut self, configuration: Configuration) -> Result<Outcome, CatalogueError> {
        let (equal, rejected) = self
            .sweeps
            .entry(configuration.mask())
            .or_insert_with(|| sweep(configuration))
            .clone()?;
        Ok(Outcome::passed(format!(
            "the {configuration} lane template substitutes to the route builder's routes on \
             {equal} layouts (every RAM exponent, the widest and narrowest RAM chunks, high \
             lowest-address bits) and rejects {rejected} more exactly where the builder does"
        )))
    }
}

fn sweep(configuration: Configuration) -> Result<(usize, usize), CatalogueError> {
    let layouts = lane_template_layouts(configuration)
        .map_err(|error| defect(format!("{configuration}: no boundary layout: {error}")))?;
    let (mut equal, mut rejected) = (0, 0);
    for layout in &layouts {
        match check_lane_template(layout, false) {
            Ok(LaneTemplateCheck::Equal { .. }) => equal += 1,
            Ok(LaneTemplateCheck::Rejected(_)) => rejected += 1,
            Err(disagreement) => {
                return Err(defect(format!(
                    "{configuration}: the lane template and the route builder differ on \
                     {layout:?}: {disagreement}"
                )))
            }
        }
    }
    Ok((equal, rejected))
}

/// No source under [`REMOVED_INPUTS`] names a removed proof-dependent lane-route input.
pub fn generated_lane_routes(root: &Path) -> Result<Outcome, CatalogueError> {
    let (directories, names) = REMOVED_INPUTS;
    let mut files = 0;
    for directory in directories {
        let path = root.join(directory);
        if !path.is_dir() {
            return Err(defect(format!("`{directory}` is not a directory")));
        }
        scan(root, &path, names, &mut files)?;
    }
    Ok(Outcome::passed(format!(
        "{files} verifier, census guest and census tool sources and docs name no removed \
         proof-dependent lane-route input ({}); `RouteTensors::lane` reads only the checked \
         layout and the compiled template",
        names.join(", ")
    )))
}

fn scan(root: &Path, path: &Path, names: &[&str], files: &mut usize) -> Result<(), CatalogueError> {
    let unreadable = |error: Error| defect(format!("{}: {error}", path.display()));
    if path.is_dir() {
        let mut children = fs::read_dir(path)
            .map_err(unreadable)?
            .map(|child| child.map(|child| child.path()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(unreadable)?;
        children.sort();
        for child in children {
            if child.file_name().is_some_and(|name| name != "target") {
                scan(root, &child, names, files)?;
            }
        }
        return Ok(());
    }
    if !path
        .extension()
        .is_some_and(|extension| ["rs", "sh", "md"].iter().any(|kind| extension == *kind))
    {
        return Ok(());
    }
    let text = fs::read_to_string(path).map_err(unreadable)?;
    *files += 1;
    match names.iter().find(|name| text.contains(*name)) {
        Some(name) => Err(defect(format!(
            "{} names the removed lane-route input `{name}`",
            path.strip_prefix(root).unwrap_or(path).display()
        ))),
        None => Ok(()),
    }
}
