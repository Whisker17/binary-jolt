use std::{env, error::Error, path::Path, process::Command, str};

mod mixed_guest;

fn main() -> Result<(), Box<dyn Error>> {
    let rustc = Command::new(env::var_os("RUSTC").ok_or("Cargo did not set RUSTC")?)
        .arg("--version")
        .output()?;
    if !rustc.status.success() {
        return Err("could not identify the benchmark compiler".into());
    }
    for source in [
        "build.rs",
        "mixed_guest.rs",
        "mixed_layout.elf",
        "../binary-jolt-arith/tests/suite/common/asm.rs",
    ] {
        println!("cargo:rerun-if-changed={source}");
    }
    println!(
        "cargo:rustc-env=BENCH_RUSTC={}",
        str::from_utf8(&rustc.stdout)?.trim()
    );
    let out_dir = env::var("OUT_DIR")?;
    // Cargo's PROFILE reports the parent profile for custom profiles.
    let profile = Path::new(&out_dir)
        .ancestors()
        .nth(3)
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .ok_or("could not identify the Cargo profile directory")?;
    for (key, value) in [
        ("BENCH_PROFILE", profile.to_owned()),
        (
            "BENCH_FEATURES",
            env::var("CARGO_CFG_FEATURE").unwrap_or_default(),
        ),
        ("BENCH_RUSTFLAGS", env::var("CARGO_ENCODED_RUSTFLAGS")?),
    ] {
        println!("cargo:rustc-env={key}={value}");
    }
    mixed_guest::write_template(Path::new(&out_dir))?;
    Ok(())
}
