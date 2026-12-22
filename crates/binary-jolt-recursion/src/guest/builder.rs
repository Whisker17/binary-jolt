use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use crate::provenance::sha256;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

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
        let inventory = repo.join("crates/binary-jolt-trace/tests/gf128/inventory-runtime.py");
        let bytes = fs::read(&elf)?;
        if let Some(expected) = cap {
            let record: Value =
                serde_json::from_slice(&fs::read(elf.with_added_extension("build.json"))?)?;
            check_cap(&record, &bytes, expected)?;
        }
        let traps = self.inventory(&elf, &bytes, &inventory)?;
        Ok(GuestImage { elf: bytes, traps })
    }

    fn inventory(&self, elf: &Path, bytes: &[u8], script: &Path) -> PipelineResult<String> {
        let elf_hash = sha256(bytes);
        let tool = resolve_tool(&self.llvm_objdump)?;
        // Use the installed executable's identity instead of spawning --version on hits.
        let mut key = Sha256::new();
        key.update(&elf_hash);
        key.update(Sha256::digest(fs::read(script)?));
        key.update(self.llvm_objdump.as_os_str().as_encoded_bytes());
        key.update(tool.as_os_str().as_encoded_bytes());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let stat = tool.metadata()?;
            key.update(stat.dev().to_le_bytes());
            key.update(stat.ino().to_le_bytes());
            key.update(stat.len().to_le_bytes());
            key.update(stat.ctime().to_le_bytes());
            key.update(stat.ctime_nsec().to_le_bytes());
            key.update(stat.mtime().to_le_bytes());
            key.update(stat.mtime_nsec().to_le_bytes());
        }
        #[cfg(not(unix))]
        key.update(Sha256::digest(fs::read(&tool)?));

        let cache = self.target.join("rv64im-census/release/trap-cache");
        fs::create_dir_all(&cache)?;
        let path = cache.join(hex::encode(key.finalize()));
        if let Ok(entry) = fs::read_to_string(&path) {
            if let Some((checksum, traps)) = entry.split_once('\n') {
                if checksum == sha256(traps.as_bytes()) {
                    return Ok(traps.to_owned());
                }
            }
        }

        let mut temp = NamedTempFile::new_in(cache)?;
        let status = Command::new("python3")
            .stdout(Stdio::null())
            .arg("-B")
            .arg(script)
            .arg(elf)
            .arg("--objdump")
            .arg(&self.llvm_objdump)
            .arg("--write-manifest")
            .arg(temp.path())
            .status()?;
        if !status.success() {
            return Err("failed to inventory the recursion node guest".into());
        }
        let traps = fs::read_to_string(temp.path())?;
        let manifest: Value = serde_json::from_str(&traps)?;
        if manifest["elf_sha256"] != elf_hash
            || !manifest["sites"].as_array().is_some_and(|sites| {
                !sites.is_empty()
                    && sites.iter().all(|site| {
                        site["address"].is_u64()
                            && site["word"]
                                .as_str()
                                .and_then(|word| word.strip_prefix("0x"))
                                .is_some_and(|word| u32::from_str_radix(word, 16).is_ok())
                    })
            })
        {
            return Err("invalid trap inventory for the recursion node guest".into());
        }
        // Only publish validated output. Checksum the original text to preserve exact bytes.
        writeln!(temp, "{}", sha256(traps.as_bytes()))?;
        temp.write_all(traps.as_bytes())?;
        let _ = temp.persist(path)?;
        Ok(traps)
    }
}

fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use libc::X_OK;
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: `cpath` is a valid NUL-terminated path buffer for the duration of the call.
        unsafe { libc::access(cpath.as_ptr(), X_OK) == 0 }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn resolve_tool(path: &Path) -> PipelineResult<PathBuf> {
    if path.components().count() == 1 {
        if let Some(paths) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&paths) {
                let candidate = dir.join(path);
                if is_executable(&candidate) {
                    return Ok(candidate.canonicalize()?);
                }
            }
        }
        return Err(format!("cannot find executable {} on PATH", path.display()).into());
    }
    Ok(path.canonicalize()?)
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
    // keep: (c) cache hits preserve the exact inventory and bind each input independently
    #[test]
    fn inventory_reuses_only_matching_inputs() -> PipelineResult<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let elf = root.join("node");
        let script = root.join("inventory.py");
        let counter = root.join("runs");
        let mut builder = CensusGuestBuilder {
            target: root.to_owned(),
            build_runner: PathBuf::new(),
            llvm_objdump: root.join("objdump"),
        };
        let stub = r"import hashlib, json, pathlib, sys
elf = pathlib.Path(sys.argv[1])
with elf.with_name('runs').open('a') as f:
    f.write('x')
pathlib.Path(sys.argv[-1]).write_text(json.dumps({
    'elf_sha256': hashlib.sha256(elf.read_bytes()).hexdigest(),
    'sites': [{'address': 4, 'word': '0x00100073'}]
}) + '\n')
";
        fs::write(&script, stub)?;
        fs::write(&builder.llvm_objdump, "v1")?;
        fs::write(&elf, "a")?;
        let run = |builder: &CensusGuestBuilder| builder.inventory(&elf, &fs::read(&elf)?, &script);
        let first = run(&builder)?;
        assert_eq!(first, run(&builder)?);
        assert_eq!(fs::read(&counter)?, b"x");
        let cache = root.join("rv64im-census/release/trap-cache");
        let entry = fs::read_dir(&cache)?.next().ok_or("no cache entry")??;
        fs::write(entry.path(), "invalid")?;
        assert_eq!(first, run(&builder)?);
        assert_eq!(first, run(&builder)?);
        assert_eq!(fs::read(&counter)?, b"xx");
        let corrupted = format!("{}\n{{}}", sha256(first.as_bytes()));
        fs::write(entry.path(), corrupted)?;
        assert_eq!(first, run(&builder)?);
        assert_eq!(first, run(&builder)?);
        assert_eq!(fs::read(&counter)?, b"xxx");
        fs::write(&elf, "b")?;
        assert_ne!(first, run(&builder)?);
        fs::write(script.as_path(), format!("{stub}# revision\n"))?;
        let _ = run(&builder)?;
        fs::write(&builder.llvm_objdump, "version two")?;
        let _ = run(&builder)?;
        builder.llvm_objdump = root.join("another");
        fs::write(&builder.llvm_objdump, "version two")?;
        let _ = run(&builder)?;
        assert_eq!(fs::read(&counter)?, b"xxxxxxx");
        Ok(())
    }
}
