#[cfg(all(
    feature = "census-bin",
    not(any(
        feature = "maintained",
        feature = "profiling",
        feature = "ledger",
        feature = "compact",
    )),
))]
compile_error!("census-bin requires --features maintained or --features profiling");

#[cfg(feature = "node")]
mod build_aggregator;

#[cfg(feature = "compact")]
use binary_jolt_census_layout::CONFIGURATION;
use binary_jolt_census_layout::HEAP_BYTES;
#[cfg(any(feature = "maintained", feature = "ledger", feature = "compact"))]
use binary_jolt_census_layout::LENGTH_WORD_BYTES;
#[cfg(feature = "compact")]
use binary_jolt_census_layout::{input_address_with_output, OUTPUT_BYTES};
#[cfg(feature = "compact")]
use binary_jolt_verifier::admission::descriptor::rows;
#[cfg(feature = "compact")]
use common::constants::XLEN;
#[cfg(any(feature = "maintained", feature = "ledger", feature = "compact"))]
use std::path::Path;
use std::{env, error::Error, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rustc-check-cfg=cfg(census_heap_boundary_test)");
    let riscv = env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("riscv64");
    if riscv {
        configure_guest_linker()?;
    }
    #[cfg(any(
        feature = "node",
        feature = "maintained",
        feature = "ledger",
        feature = "compact"
    ))]
    {
        let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing build directory")?);
        #[cfg(any(feature = "maintained", feature = "ledger", feature = "compact"))]
        write_trusted_contexts(&out)?;
        #[cfg(feature = "node")]
        build_aggregator::configure(&out, riscv)?;
    }
    Ok(())
}

fn configure_guest_linker() -> Result<(), Box<dyn Error>> {
    let script =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing manifest directory")?)
            .join("link.ld");
    // Relink the same guest with a small arena for the allocation refusal test.
    let heap_bytes = if env::var_os("BINARY_JOLT_RECURSION_TEST_OOM").is_some() {
        64 * 1024
    } else {
        HEAP_BYTES
    };
    println!("cargo:rustc-link-arg=--defsym=__census_heap_bytes={heap_bytes}");
    if cfg!(any(
        feature = "node",
        all(feature = "compact", feature = "test-utils")
    )) {
        let stack = if cfg!(feature = "node") {
            1 << 19
        } else {
            1 << 18
        };
        println!("cargo:rustc-link-arg=--defsym=__census_stack_bytes={stack}");
    }
    #[cfg(feature = "compact")]
    {
        let mut input_bytes = if cfg!(feature = "test-utils") {
            (1 << 19) - LENGTH_WORD_BYTES - OUTPUT_BYTES - 16
        } else {
            1 << 18
        };
        println!("cargo:rerun-if-env-changed=BINARY_JOLT_CENSUS_REQUEST_LIMIT");
        if let Some(limit) = env::var_os("BINARY_JOLT_CENSUS_REQUEST_LIMIT") {
            let limit: usize = limit.to_str().ok_or("invalid request limit")?.parse()?;
            if !(LENGTH_WORD_BYTES..=input_bytes).contains(&limit)
                || !limit.is_multiple_of(LENGTH_WORD_BYTES)
            {
                return Err(
                    "request limit must be aligned and narrow the existing input aperture".into(),
                );
            }
            input_bytes = limit;
        }
        println!("cargo:rustc-env=BINARY_JOLT_CENSUS_INPUT_BYTES={input_bytes}");
        pinned_symbol("__census_input_bytes", input_bytes);
        #[cfg(feature = "test-utils")]
        let descriptor = rows::benchmark(CONFIGURATION, 2)?;
        #[cfg(not(feature = "test-utils"))]
        let descriptor = rows::fixture(CONFIGURATION, 2)?;
        let log_ram_words = descriptor.fields().sizes.ram_bits.ilog2();
        let ram_end = input_address_with_output(input_bytes + LENGTH_WORD_BYTES, OUTPUT_BYTES)
            + ((XLEN / 8) << log_ram_words);
        pinned_symbol("__census_ram_end", ram_end);
    }
    println!("cargo:rerun-if-env-changed=BINARY_JOLT_CENSUS_TEST_HEAP_BOUNDARY");
    if env::var_os("BINARY_JOLT_CENSUS_TEST_HEAP_BOUNDARY").is_some() {
        if !cfg!(feature = "compact") {
            return Err("heap boundary test requires a compact guest".into());
        }
        println!("cargo:rustc-cfg=census_heap_boundary_test");
    }
    println!("cargo:rustc-link-arg=-T{}", script.display());
    println!("cargo:rustc-link-arg=--no-relax");
    println!("cargo:rerun-if-changed=link.ld");
    println!("cargo:rerun-if-env-changed=BINARY_JOLT_RECURSION_TEST_OOM");
    #[cfg(any(feature = "maintained", feature = "ledger", feature = "compact"))]
    pinned_symbol("__census_supplied_length_bytes", LENGTH_WORD_BYTES);
    Ok(())
}

#[cfg(any(feature = "maintained", feature = "ledger", feature = "compact"))]
fn pinned_symbol(name: &str, value: usize) {
    println!("cargo:rustc-link-arg-bin=keccak-rv-verifier-guest=--defsym={name}={value}");
}

#[cfg(any(feature = "maintained", feature = "ledger", feature = "compact"))]
fn write_trusted_contexts(out: &Path) -> Result<(), Box<dyn Error>> {
    use std::{fmt::Write, fs};

    const NAME: &str = "BINARY_JOLT_CENSUS_TRUSTED_CONTEXT";
    println!("cargo:rerun-if-env-changed={NAME}");
    let mut contexts = String::from("&[\n");
    if let Some(paths) = env::var_os(NAME) {
        for (index, path) in env::split_paths(&paths).enumerate() {
            println!("cargo:rerun-if-changed={}", path.display());
            fs::copy(path, out.join(format!("context-{index}.bin")))?;
            writeln!(
                contexts,
                "include_bytes!(concat!(env!(\"OUT_DIR\"), \"/context-{index}.bin\")),"
            )?;
        }
    }
    contexts.push(']');
    fs::write(out.join("contexts.rs"), contexts)?;
    Ok(())
}
