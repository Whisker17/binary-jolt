use binary_jolt_recursion::ethblock_memory;

use common::jolt_device::{MemoryConfig, MemoryLayout};
use ethblock_memory::ETHEREUM_BLOCK_MEMORY;
use object::{File as ObjectFile, Object};
use serde_json::{Error as JsonError, Value};
use std::error::Error;

/// Source rows per streamed batch. The producer adapts each batch in one
/// round trip into the Rayon pool, so this sets how often it waits on that
/// pool; a batch's source rows take 5 MiB.
pub(crate) const SOURCE_BATCH: usize = 1 << 16;

/// Legacy guests use the public-input layout and RAM exponent recorded with their ELF.
pub(crate) fn block_memory(
    elf: &[u8],
) -> Result<(MemoryConfig, Option<u8>), Box<dyn Error + Send + Sync>> {
    if ObjectFile::parse(elf)?
        .symbol_by_name("__jeth_advice_start")
        .is_some()
    {
        return Ok((ETHEREUM_BLOCK_MEMORY, None));
    }
    let (memory, exponent) = archived_block_memory()?;
    Ok((memory, Some(exponent)))
}

pub(crate) fn archived_block_memory() -> Result<(MemoryConfig, u8), JsonError> {
    let manifest: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/real/rv64im-zicclsm-xkeccak-trusted.json"
    ))?;
    let layout: MemoryLayout = serde_json::from_value(manifest["setup"]["layout"].clone())?;
    let ram_exponent = serde_json::from_value(manifest["census"]["log_K_ram"].clone())?;
    Ok((
        MemoryConfig {
            max_input_size: layout.max_trusted_advice_size,
            max_untrusted_advice_size: 0,
            max_output_size: layout.max_output_size,
            stack_size: layout.stack_size,
            heap_size: layout.heap_size,
            ..ETHEREUM_BLOCK_MEMORY
        },
        ram_exponent,
    ))
}
