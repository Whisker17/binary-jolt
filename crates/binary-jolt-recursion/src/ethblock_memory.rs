use common::jolt_device::MemoryConfig;

/// Memory reserved by the Ethereum block guest before the host loads its image.
pub const ETHEREUM_BLOCK_MEMORY: MemoryConfig = MemoryConfig {
    max_input_size: 0,
    max_trusted_advice_size: 0,
    max_untrusted_advice_size: 32 << 20,
    max_output_size: 80,
    stack_size: 32 << 20,
    heap_size: 1536 << 20,
    program_size: None,
};

// The guest writes the final output word as its phase, and the host checks every byte.
const _: () = assert!(ETHEREUM_BLOCK_MEMORY.max_output_size.is_multiple_of(8));

/// Root, block hash and gas, before the optional phase word.
pub const RESULT_BYTES: usize = 72;

/// Match the block guest's output layout, including its zero final phase.
pub fn expected_output_bytes(expected: &[u8], phase_bytes: usize) -> Result<Vec<u8>, &'static str> {
    if expected.len() != RESULT_BYTES {
        return Err("expected root, hash and gas must use 72 bytes");
    }
    if phase_bytes != 0 && phase_bytes != size_of::<u64>() {
        return Err("phase bytes must be 0 or 8");
    }
    let mut output = Vec::with_capacity(RESULT_BYTES + phase_bytes);
    output.extend_from_slice(expected);
    output.resize(RESULT_BYTES + phase_bytes, 0);
    Ok(output)
}
