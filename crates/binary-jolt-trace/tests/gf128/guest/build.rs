use std::{env, path::PathBuf};

fn main() {
    let script = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("link.ld");
    let heap = if env::var_os("CARGO_FEATURE_RUNTIME_CONTRACT").is_some() {
        2 * 1024 * 1024
    } else {
        65536
    };
    println!("cargo:rustc-link-arg=--defsym=__census_heap_bytes={heap}");
    println!("cargo:rustc-link-arg=-T{}", script.display());
    println!("cargo:rustc-link-arg=--no-relax");
    println!("cargo:rerun-if-changed=link.ld");
}
