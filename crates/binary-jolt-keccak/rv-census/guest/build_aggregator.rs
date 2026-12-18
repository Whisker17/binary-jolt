use binary_jolt_census_layout::{NODE_ADVICE_BYTES, UNION_PUBLIC_BYTES};
use binary_jolt_verifier::admission::descriptor::{rows, RegistrationDescriptor};
use std::{error::Error, fs, path::Path};

pub(super) fn configure(out: &Path, riscv: bool) -> Result<(), Box<dyn Error>> {
    let row = rows::node()?;
    #[cfg(feature = "node-experimental")]
    {
        use binary_jolt_verifier::admission::descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP;
        use std::env::{self, VarError};
        const CAP: &str = "BINARY_JOLT_NODE_CHUNK_CAP";
        println!("cargo:rerun-if-env-changed={CAP}");
        let limit = match env::var(CAP) {
            Ok(value) => value.parse::<u32>()?,
            Err(VarError::NotPresent) => CONTINUATION_ADVICE_CHUNK_CAP,
            Err(error) => return Err(error.into()),
        };
        if !(2..=CONTINUATION_ADVICE_CHUNK_CAP).contains(&limit) {
            return Err("invalid experimental Node chunk cap".into());
        }
        fs::write(out.join("node-chunk-cap.rs"), limit.to_string())?;
    }
    let digest = row.digest().0;
    let bytes = row.encode();
    fs::write(
        out.join("node-registration.rs"),
        format!(
            "pub const NODE_DESCRIPTOR_DIGEST: DescriptorDigest = DescriptorDigest({digest:?});\n\
             pub const NODE_DESCRIPTOR_BYTES: &[u8] = &{bytes:?};\n"
        ),
    )?;
    if riscv {
        configure_advised_linker(out, UNION_PUBLIC_BYTES, NODE_ADVICE_BYTES, &row)?;
        println!("cargo:rustc-link-arg-bin=node-rv-verifier-guest=--defsym=__census_node=1");
    }
    Ok(())
}

fn configure_advised_linker(
    out: &Path,
    input_bytes: usize,
    advice_bytes: usize,
    descriptor: &RegistrationDescriptor,
) -> Result<(), Box<dyn Error>> {
    use binary_jolt_verifier::join::union::NODE_OUTPUT_BYTES;
    use common::constants::XLEN;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use std::{fmt::Write, fs};

    // The canonical MMIO region depends only on the four I/O capacities.
    let bin = "node-rv-verifier-guest";
    let layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: input_bytes as u64,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: advice_bytes as u64,
        max_output_size: NODE_OUTPUT_BYTES as u64,
        stack_size: 0,
        heap_size: 0,
        program_size: Some(0),
    })?;
    // The padded child frames require a word-aligned aperture.
    if !layout
        .untrusted_advice_start
        .is_multiple_of(align_of::<u64>() as u64)
    {
        return Err("the advice aperture must be word aligned".into());
    }
    let mut constants = String::new();
    for (constant, symbol, value) in [
        ("INPUT_BYTES", "input_bytes", layout.max_input_size),
        ("OUTPUT_BYTES", "output_bytes", layout.max_output_size),
        (
            "ADVICE_BYTES",
            "advice_bytes",
            layout.max_untrusted_advice_size,
        ),
        ("INPUT_ADDRESS", "input_address", layout.input_start),
        ("OUTPUT_ADDRESS", "output_address", layout.output_start),
        (
            "ADVICE_ADDRESS",
            "advice_address",
            layout.untrusted_advice_start,
        ),
    ] {
        writeln!(constants, "const {constant}: usize = {value};")?;
        println!("cargo:rustc-link-arg-bin={bin}=--defsym=__census_{symbol}={value}");
    }
    let log_ram_words = descriptor.fields().sizes.ram_bits.ilog2();
    let ram_end = layout.get_lowest_address() + (((XLEN / 8) as u64) << log_ram_words);
    println!("cargo:rustc-link-arg-bin={bin}=--defsym=__census_ram_end={ram_end}");
    fs::write(out.join("node-io.rs"), constants)?;
    Ok(())
}
