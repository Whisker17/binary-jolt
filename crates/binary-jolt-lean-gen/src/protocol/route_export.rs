//! Compares the lane route tensors that `BinaryJoltQed/ExportRoutes.lean` writes from
//! `Protocol/Routes.lean` with Rust's `RouteTensors::lane`
//! (`binary-jolt-verifier/src/public/routes.rs`), entry by entry, at the layouts of
//! `Tests/Protocol/Routes.lean`.

use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use binary_jolt_arith::Layout;
use binary_jolt_verifier::public::routes::{RouteEntry, RouteTensors};

use super::route_tests::{route_layouts, ROUTERS};

/// Chunk widths as `ExportRoutes.lean` reads them: decimal, separated by commas.
fn widths(chunks: impl Iterator<Item = u8>) -> String {
    chunks.map(|w| w.to_string()).collect::<Vec<_>>().join(",")
}

/// One input line of `ExportRoutes.lean`.
fn request(layout: &Layout) -> String {
    format!(
        "{} {} {}",
        widths(layout.ram_ra().iter().map(|chunk| chunk.bits())),
        widths(layout.bytecode_ra().iter().map(|chunk| chunk.bits())),
        layout.lowest_address()
    )
}

/// A directory this run creates for itself. Exclusive creation keeps a run from reading
/// another run's export; removal on drop is best effort.
struct ExportDir(PathBuf);

impl ExportDir {
    /// Creates a new directory under the system temporary directory, failing rather than
    /// reusing one that exists.
    fn create() -> Result<Self, Box<dyn Error>> {
        static RUNS: AtomicUsize = AtomicUsize::new(0);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!(
            "binary-jolt-route-export-{}-{nanos}-{}",
            std::process::id(),
            RUNS.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).map_err(|e| format!("creating {}: {e}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for ExportDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The little-endian words of the export, read in order.
struct Words<'a> {
    bytes: &'a [u8],
}

impl Words<'_> {
    fn next(&mut self) -> Result<usize, Box<dyn Error>> {
        let (word, rest) = self
            .bytes
            .split_first_chunk::<4>()
            .ok_or("the Lean export ends early")?;
        self.bytes = rest;
        Ok(usize::try_from(u32::from_le_bytes(*word))?)
    }

    fn entries(&mut self) -> Result<Vec<RouteEntry>, Box<dyn Error>> {
        let count = self.next()?;
        (0..count)
            .map(|_| {
                Ok(RouteEntry {
                    column: self.next()?,
                    source: self.next()?,
                    selector: self.next()?,
                })
            })
            .collect()
    }
}

/// Runs `ExportRoutes.lean` in the Lean project at `root` (after `lake build`) and compares
/// its entries with Rust's at every layout and router. Returns the number of entries compared.
///
/// # Errors
///
/// Fails when Rust cannot build a layout's routes, when `lake lean ExportRoutes.lean` fails,
/// or at the first layout and router whose entries differ.
pub fn check_route_export(root: &Path) -> Result<usize, Box<dyn Error>> {
    let layouts = route_layouts()?;
    let dir = ExportDir::create()?;
    let (input, output) = (dir.0.join("layouts.txt"), dir.0.join("routes.bin"));
    let mut lines = String::new();
    for (_, layout) in &layouts {
        writeln!(lines, "{}", request(layout))?;
    }
    std::fs::write(&input, lines).map_err(|e| format!("writing {}: {e}", input.display()))?;
    let status = Command::new("lake")
        .args(["lean", "ExportRoutes.lean"])
        .current_dir(root)
        .env("ROUTE_EXPORT_IN", &input)
        .env("ROUTE_EXPORT_OUT", &output)
        .status()
        .map_err(|e| {
            format!(
                "running lake lean ExportRoutes.lean in {}: {e}",
                root.display()
            )
        })?;
    if !status.success() {
        return Err(format!(
            "lake lean ExportRoutes.lean in {} failed: {status}",
            root.display()
        )
        .into());
    }
    let bytes = std::fs::read(&output).map_err(|e| format!("reading {}: {e}", output.display()))?;
    let mut words = Words { bytes: &bytes };
    let mut compared = 0;
    for (name, layout) in &layouts {
        let tensors = RouteTensors::lane(layout, false).map_err(|e| format!("{name}: {e:?}"))?;
        for router in ROUTERS {
            let lean = words.entries()?;
            let rust = tensors
                .entries(router)
                .map_err(|e| format!("{name}: {e:?}"))?;
            if let Some(i) = (0..lean.len().max(rust.len())).find(|&i| lean.get(i) != rust.get(i)) {
                return Err(format!(
                    "{name}, {router:?}: entry {i} is {:?} in Lean and {:?} in Rust \
                     ({} Lean entries, {} Rust entries)",
                    lean.get(i),
                    rust.get(i),
                    lean.len(),
                    rust.len()
                )
                .into());
            }
            compared += rust.len();
        }
    }
    if !words.bytes.is_empty() {
        return Err("the Lean export has trailing words".into());
    }
    Ok(compared)
}
