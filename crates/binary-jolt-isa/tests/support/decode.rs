use binary_jolt_isa::decode_elf_with_mode;
use sha2::{Digest, Sha256};
use std::{fmt::Write, fs, path::Path};
#[path = "mod.rs"]
pub mod support;
use support::{profile, BITS, MODES};

pub fn digest(root: &Path, path: &str) -> String {
    let mut actual = String::new();
    let bytes = fs::read(root.join(path)).unwrap();
    for bits in BITS {
        for mode in MODES {
            let image = decode_elf_with_mode(&bytes, &profile(bits), mode);
            let hash = hex::encode(Sha256::digest(format!("{image:?}")));
            writeln!(actual, "{path} {bits} {mode:?} {hash}").unwrap();
        }
    }

    actual
}
