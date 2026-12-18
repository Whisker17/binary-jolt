use binary_jolt_isa::{BinaryJoltExtension, DecodeMode, Profile};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const MODES: [DecodeMode; 2] = [DecodeMode::Strict, DecodeMode::DataHoles];
pub const BITS: Range<u8> = 0..32;

pub fn profile(bits: u8) -> Profile {
    [
        BinaryJoltExtension::M,
        BinaryJoltExtension::Zbc,
        BinaryJoltExtension::Xgf128,
        BinaryJoltExtension::Xkeccak,
        BinaryJoltExtension::Xbigint,
    ]
    .into_iter()
    .enumerate()
    .fold(Profile::RV64I, |profile, (index, extension)| {
        if bits & (1 << index) == 0 {
            profile
        } else {
            profile.with(extension)
        }
    })
}

pub fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every committed ELF in `git ls-files` order. A source copy without `.git`
/// is walked instead, so an ELF missing from it or added to it changes the list.
pub fn elf_paths() -> Vec<String> {
    let root = repository();
    let paths = if root.join(".git").exists() {
        let output = Command::new("git")
            .args(["ls-files", "--", "*.elf"])
            .current_dir(root)
            .output()
            .unwrap();
        assert!(output.status.success());
        let paths = String::from_utf8(output.stdout).unwrap();
        paths.lines().map(str::to_owned).collect()
    } else {
        let mut paths = Vec::new();
        walk_elfs(&root, &root, &mut paths);
        paths.sort_unstable();
        paths
    };
    assert!(!paths.is_empty(), "no committed ELF fixtures");
    paths
}

/// Collects root-relative ELF paths outside Cargo `target` directories.
fn walk_elfs(root: &Path, directory: &Path, paths: &mut Vec<String>) {
    for entry in fs::read_dir(directory).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() {
            if entry.file_name() != "target" {
                walk_elfs(root, &path, paths);
            }
        } else if path.extension().is_some_and(|extension| extension == "elf") {
            let relative = path.strip_prefix(root).unwrap();
            paths.push(relative.to_str().unwrap().to_owned());
        }
    }
}
