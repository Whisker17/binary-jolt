use std::{error::Error, io, path::Path};

use binary_jolt_planner::sweeps;

fn main() -> Result<(), Box<dyn Error>> {
    let name = std::env::args()
        .nth(1)
        .ok_or("expected bitz, transcript or public")?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    serde_json::to_writer(io::stdout().lock(), &sweeps::compute(&root, &name)?)?;
    Ok(())
}
