//! In-process verifier data generators and the independent Python vector renderer.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Result as IoResult};
use std::path::Path;
use std::process::{Command, Stdio};

use crate::{check, johnson_tables, parameter_sets, parse_manifest, JOHNSON_COMMAND};
use binary_jolt_verifier::public::routes::lane_routes_fresh;

use super::stage::{Mode, Outcome};
use super::CatalogueError;

pub const WHIR_MANIFEST: &str = "scripts/binary_jolt_johnson_schedules.json";
pub const WHIR_TABLES: &str = "crates/binary-jolt-verifier/src/whir";
pub const PLANS: &str = "crates/binary-jolt-verifier/src/bitz/piop/weight/plans.rs";
pub const FRONTIER: &str = "crates/binary-jolt-verifier/src/bitz/plan/schedule/frontier.rs";
pub const VECTOR_TABLES: &str = "crates/binary-jolt-verifier/src/bitz/plan/tables.rs";
pub const VECTORS: &str =
    "crates/binary-jolt-verifier/tests/vectors/binary_jolt_bitz_planner_vectors.json";
pub const LANE_ROUTES: &str = "crates/binary-jolt-verifier/src/public/routes/lane_routes.bin";

/// A generator's outcome and the repository paths of the assets it owns.
pub struct Generated {
    pub outcome: Outcome,
    pub assets: Vec<String>,
}

fn generator(owner: &str, message: impl ToString) -> CatalogueError {
    CatalogueError::Generator {
        owner: owner.to_owned(),
        message: message.to_string(),
    }
}

/// Certifies the WHIR manifest and compares or writes the four Johnson tables.
pub fn whir(root: &Path, mode: Mode) -> Result<Generated, CatalogueError> {
    let owner = "gen_whir_schedules";
    let text = fs::read_to_string(root.join(WHIR_MANIFEST))
        .map_err(|error| generator(owner, format!("{WHIR_MANIFEST}: {error}")))?;
    let manifest =
        parse_manifest(&text, &parameter_sets()).map_err(|error| generator(owner, error))?;
    let certified = check(&manifest).map_err(|error| generator(owner, error))?;
    let tables = johnson_tables(&certified).map_err(|error| generator(owner, error))?;
    let mut assets = vec![WHIR_MANIFEST.to_owned()];
    for table in tables {
        let relative = format!("{WHIR_TABLES}/{}", table.file);
        let path = root.join(&relative);
        match mode {
            Mode::Write => {
                let _ = write_changed(&path, table.text.as_bytes())
                    .map_err(|error| generator(owner, format!("{relative}: {error}")))?;
            }
            Mode::Check => {
                if fs::read_to_string(&path).ok().as_deref() != Some(table.text.as_str()) {
                    return Err(generator(
                        owner,
                        format!("{relative} is stale; run `{JOHNSON_COMMAND}`"),
                    ));
                }
            }
        }
        assets.push(relative);
    }
    Ok(Generated {
        outcome: Outcome::passed(format!(
            "the manifest certifies; the four Johnson tables {}. The schedule re-search runs \
             in `gen_whir_schedules --check` (binary-jolt-ledger.yml)",
            match mode {
                Mode::Check => "match it",
                Mode::Write => "were written from it",
            }
        )),
        assets,
    })
}

/// The variables that make a verifier generator test write its tracked asset. A
/// subprocess never inherits them: check mode must not write, and write mode sets only the
/// selected one.
pub const WRITE_SWITCHES: [&str; 2] = ["BITZ_WRITE_PLANS", "BITZ_WRITE_FRONTIER"];

/// A command from the repository root, with its standard output on our standard error so
/// the JSON report alone reaches standard output, and only `write` among the write switches.
pub fn command(root: &Path, program: &OsString, args: &[&str], write: Option<&str>) -> Command {
    let mut command = Command::new(program);
    let _ = command
        .args(args)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::from(io::stderr()));
    for variable in WRITE_SWITCHES {
        let _ = command.env_remove(variable);
    }
    if let Some(variable) = write {
        let _ = command.env(variable, "1");
    }
    command
}

pub fn write_changed(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> IoResult<bool> {
    let (path, bytes) = (path.as_ref(), bytes.as_ref());
    if fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(false);
    }
    fs::write(path, bytes)?;
    Ok(true)
}

pub fn source(
    root: &Path,
    mode: Mode,
    asset: &str,
    text: String,
) -> Result<Generated, CatalogueError> {
    let path = root.join(asset);
    match mode {
        Mode::Write => {
            let _ = write_changed(&path, text.as_bytes()).map_err(|e| generator(asset, e))?;
        }
        Mode::Check if fs::read_to_string(path).as_ref().ok() != Some(&text) => {
            return Err(generator(asset, "missing or stale"));
        }
        Mode::Check => {}
    }
    Ok(Generated {
        outcome: Outcome::passed(format!("{asset} {mode:?}")),
        assets: vec![asset.to_owned()],
    })
}

pub const LANE_ROUTES_FRESH: &str =
    "public::routes::template::generate::lane_route_templates_are_fresh";

/// Rewrites `lane_routes.bin` from the route builder. The catalogue never runs it: the
/// per-entry route checks use the template compiled into this process, so the catalogue
/// must be rebuilt after the asset changes.
pub const LANE_ROUTES_COMMAND: &str = "cargo nextest run --release -p binary-jolt-verifier \
     --features test-utils --lib --run-ignored only \
     -E 'test(=public::routes::template::generate::write_lane_route_templates)'";

/// Compares the lane route templates the verifier embeds with the route builder's symbolic
/// factors over masks 0..63, in both modes.
pub fn lane_routes(root: &Path) -> Result<Generated, CatalogueError> {
    lane_route_freshness(|test| {
        let bytes = fs::read(root.join(LANE_ROUTES)).map_err(|e| generator(test, e))?;
        if !lane_routes_fresh()
            || bytes
                != include_bytes!("../../../binary-jolt-verifier/src/public/routes/lane_routes.bin")
                    .as_slice()
        {
            return Err(generator(test, "stale embedded lane routes"));
        }
        Ok(())
    })
}

/// [`lane_routes`] with the test runner supplied. A failure names the regeneration command
/// instead of running it.
pub fn lane_route_freshness(
    mut run: impl FnMut(&str) -> Result<(), CatalogueError>,
) -> Result<Generated, CatalogueError> {
    run(LANE_ROUTES_FRESH).map_err(|error| {
        generator(
            LANE_ROUTES_FRESH,
            format!(
                "{error}; if {LANE_ROUTES} is stale, regenerate it with `{LANE_ROUTES_COMMAND}`, \
                 then rerun the catalogue so it rebuilds against the new template"
            ),
        )
    })?;
    Ok(Generated {
        outcome: Outcome::passed(format!(
            "`{LANE_ROUTES_FRESH}` confirms that the embedded template words equal the route \
             builder's symbolic factors over masks 0..63; the build rejects an asset with a \
             duplicated or missing RAM order bit"
        )),
        assets: vec![LANE_ROUTES.to_owned()],
    })
}

/// Runs the BitZ planner vector generator in check or write mode.
pub fn planner_vectors(root: &Path, mode: Mode) -> Result<Generated, CatalogueError> {
    let flag = match mode {
        Mode::Check => "--check",
        Mode::Write => "--write",
    };
    crate::sweeps::publish(root, "bitz", flag)
        .map_err(|e| generator("binary_jolt_bitz_planner_vectors.py", e))?;
    Ok(Generated {
        outcome: Outcome::passed(format!(
            "`scripts/binary_jolt_bitz_planner_vectors.py {flag}` succeeded"
        )),
        assets: vec![VECTOR_TABLES.to_owned(), VECTORS.to_owned()],
    })
}
