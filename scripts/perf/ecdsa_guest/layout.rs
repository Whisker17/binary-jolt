//! Check a linked guest against Binary Jolt's committed program layout.

use binary_jolt_arith::Addon;
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::{admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK, program};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use object::{File, Object, ObjectSymbol};
use serde_json::{json, Value};
use std::{env, error::Error, fs, io};

fn main() -> Result<(), Box<dyn Error>> {
    let elf = fs::read(env::args_os().nth(1).ok_or("missing ELF")?)?;
    let config: Value = serde_json::from_str(&io::read_to_string(io::stdin())?)?;
    let size = |key: &str| {
        config["mem_conf"][key]
            .as_u64()
            .ok_or("missing fixture size")
    };
    let memory = MemoryConfig {
        max_input_size: size("max_input_size")?,
        max_output_size: size("max_output_size")?,
        max_trusted_advice_size: size("max_trusted_advice_size")?,
        max_untrusted_advice_size: size("max_untrusted_advice_size")?,
        stack_size: size("stack_size")?,
        heap_size: size("heap_size")?,
        program_size: None,
    };
    let configuration = RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);
    let guest = preprocess_with_configuration(&elf, memory, DecodeMode::DataHoles, configuration)?;
    let meta = program::describe(&guest.bytecode, &guest.image, guest.entry_pc)?.metadata;
    let mut memory = guest.memory_config;
    let size = memory.program_size.ok_or("missing program size")?;

    // The committed-mode padding of floor_scorecard/main.rs::measure_and_print.
    let image_end = meta.image_start + (1_u64 << meta.geometry.log_image_words());
    let ram_start = (RAM_START_ADDRESS - meta.lowest_address) / 8;
    let padded = 8 * (image_end - ram_start);
    memory.program_size = Some(size.max(padded));
    let layout = MemoryLayout::try_new(&memory)?;

    let file = File::parse(elf.as_slice()).map_err(|_| "invalid guest ELF")?;
    let symbol = |name: &str| {
        file.symbol_by_name(name)
            .map(|s| s.address())
            .ok_or_else(|| format!("missing linker symbol {name}"))
    };
    let bss_end = symbol("__bss_end")?;
    let padded_end = RAM_START_ADDRESS + padded;
    if bss_end > padded_end {
        return Err(
            format!("__bss_end {bss_end:#x} exceeds padded image end {padded_end:#x}").into(),
        );
    }
    let result = json!({
        "first_word": meta.image_start,
        "last_word": guest.image.last().ok_or("empty guest image")?.0,
        "padded_stack_end": layout.stack_end,
        "stack_bottom": symbol("__stack_bottom")?,
        "stack_top": symbol("__stack_top")?,
        "heap_start": symbol("__heap_start")?,
        "heap_end": symbol("__heap_end")?,
        "host_stack_top": layout.heap_end - layout.heap_size,
        "host_heap_end": layout.heap_end,
    });
    println!("{result}");
    Ok(())
}
