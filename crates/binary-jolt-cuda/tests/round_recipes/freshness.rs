#![expect(clippy::unwrap_used, reason = "generation fixtures fail their test")]

use crate::round_codegen;
use std::fs;
use std::path::PathBuf;

struct Output(PathBuf);

impl Drop for Output {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn generated_round_header_is_fresh() {
    let output = Output(
        std::env::temp_dir().join(format!("binary-jolt-round-recipes-{}", std::process::id())),
    );
    fs::create_dir_all(&output.0).unwrap();
    round_codegen::generate(&output.0).unwrap();
    assert_eq!(
        fs::read(output.0.join("round_recipes.cuh")).unwrap(),
        include_bytes!(concat!(env!("OUT_DIR"), "/round_recipes.cuh")),
    );
}
