//! Writes the generated Lean files into `BinaryJoltQed/`, or, with
//! `check-routes`, compares the lane route tensors that `BinaryJoltQed/ExportRoutes.lean` writes
//! with Rust's (after `lake build`).
//!
//! ```text
//! cargo run -p binary-jolt-lean-gen
//! cargo run -p binary-jolt-lean-gen -- check-routes
//! ```

use std::io::{stdout, Write as _};
use std::{error::Error, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../BinaryJoltQed");
    match std::env::args().nth(1).as_deref() {
        None => binary_jolt_lean_gen::write_generated(&root),
        Some("check-routes") => {
            let compared = binary_jolt_lean_gen::check_route_export(&root)?;
            writeln!(stdout(), "route export: {compared} entries agree with Rust")?;
            Ok(())
        }
        Some(other) => Err(format!("unknown command {other}; expected check-routes").into()),
    }
}
