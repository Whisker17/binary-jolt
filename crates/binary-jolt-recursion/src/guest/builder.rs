use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use serde_json::Value;
use tempfile::tempdir_in;

const CAP: &str = "BINARY_JOLT_NODE_CHUNK_CAP";

use crate::{PipelineResult, RecursionPolicy};

use super::GuestImage;

/// An image with the serialized key produced by trusted preprocessing.
pub struct PrebuiltGuest {
    pub image: GuestImage,
    pub key: Vec<u8>,
}

/// Builds the guest image that determines the recursive program key.
pub trait GuestBuilder {
    fn build(&mut self) -> PipelineResult<GuestImage>;
}

impl<F: FnMut() -> PipelineResult<GuestImage>> GuestBuilder for F {
    fn build(&mut self) -> PipelineResult<GuestImage> {
        self()
    }
}

/// Use the existing guest crate, linker flags and compiler-trap inventory.
pub struct CensusGuestBuilder {
    /// Target directory reserved for this builder while it builds and loads images.
    pub target: PathBuf,
    pub build_runner: PathBuf,
    pub llvm_objdump: PathBuf,
}

impl GuestBuilder for CensusGuestBuilder {
    fn build(&mut self) -> PipelineResult<GuestImage> {
        self.build_for(RecursionPolicy::default())
    }
}

impl CensusGuestBuilder {
    /// Select the child descriptor policy compiled into the standard Node.
    pub fn build_for(&mut self, policy: RecursionPolicy) -> PipelineResult<GuestImage> {
        let features = match policy {
            RecursionPolicy::Disabled => "node",
            RecursionPolicy::Experimental => "node,node-experimental",
        };
        self.build_node(features, None)
    }

    #[cfg(feature = "node-row-profile")]
    pub(crate) fn build_profile(&self) -> PipelineResult<GuestImage> {
        self.build_node("node,node-experimental,node-row-profile", None)
    }

    /// Compile the Node with this continuation horizon and check its build record.
    pub fn build_capped(&self, cap: u32) -> PipelineResult<GuestImage> {
        self.build_node("node-experimental", Some(cap))
    }

    fn build_node(&self, features: &str, cap: Option<u32>) -> PipelineResult<GuestImage> {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let census = repo.join("crates/binary-jolt-keccak/rv-census");
        fs::create_dir_all(&self.target)?;
        let scratch = tempdir_in(&self.target)?;
        let mut command = Command::new(&self.build_runner);
        let _ = command
            .arg("--")
            .arg("bash")
            .arg(census.join("build-guest.sh"));
        let _ = command.env("CARGO_TARGET_DIR", &self.target);
        let _ = command.env_remove("CARGO_PROFILE_RELEASE_DEBUG");
        let _ = command.env_remove("BINARY_JOLT_RECURSION_TEST_OOM");
        let _ = command.env_remove("CARGO_PROFILE_RELEASE_OPT_LEVEL");
        let _ = command.env_remove(CAP);
        if let Some(cap) = cap {
            let _ = command.env(CAP, cap.to_string());
        }
        let binary = "node-rv-verifier-guest";
        if !command
            .args([
                "--no-default-features",
                "--features",
                features,
                "--bin",
                binary,
            ])
            .status()?
            .success()
        {
            return Err("failed to build the recursion node guest".into());
        }
        let elf = self.target.join("rv64im-census/release").join(binary);
        let traps = scratch.path().join("traps.json");
        let inventory = repo.join("crates/binary-jolt-trace/tests/gf128/inventory-runtime.py");
        let status = Command::new("python3")
            .stdout(Stdio::null())
            .arg("-B")
            .arg(inventory)
            .arg(&elf)
            .arg("--objdump")
            .arg(&self.llvm_objdump)
            .arg("--write-manifest")
            .arg(&traps)
            .status()?;
        if !status.success() {
            return Err("failed to inventory the recursion node guest".into());
        }
        let bytes = fs::read(&elf)?;
        if let Some(expected) = cap {
            let record: Value =
                serde_json::from_slice(&fs::read(elf.with_added_extension("build.json"))?)?;
            check_cap(&record, &bytes, expected)?;
        }
        Ok(GuestImage {
            elf: bytes,
            traps: fs::read_to_string(traps)?,
        })
    }
}

fn check_cap(record: &Value, elf: &[u8], expected: u32) -> PipelineResult<()> {
    if record["inputs"][CAP]["value"]
        .as_str()
        .and_then(|value| value.parse().ok())
        != Some(expected)
        || record["bin"] != "node-rv-verifier-guest"
        || !record["features"].as_array().is_some_and(|features| {
            features
                .iter()
                .any(|feature| feature == "node-experimental")
        })
        || record["elf_sha256"] != crate::provenance::sha256(elf)
    {
        return Err("Node build record does not match the requested chunk cap and guest".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // keep: (e) a stale Node or another horizon cannot stand in for the requested guest
    #[test]
    fn capped_guest_checks_both_cap_and_elf() -> PipelineResult<()> {
        let record = json!({
            "inputs": {(CAP): {"value": "19"}},
            "bin": "node-rv-verifier-guest", "features": ["node", "node-experimental"],
            "elf_sha256": crate::provenance::sha256(b"node"),
        });
        check_cap(&record, b"node", 19)?;
        assert!(check_cap(&record, b"node", 18).is_err());
        assert!(check_cap(&record, b"old", 19).is_err());
        Ok(())
    }
}
