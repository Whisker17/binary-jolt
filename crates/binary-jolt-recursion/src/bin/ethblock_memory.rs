use binary_jolt_recursion::{PipelineResult, ETHEREUM_BLOCK_MEMORY};
use common::{
    constants::{RAM_START_ADDRESS, STACK_CANARY_SIZE},
    jolt_device::{MemoryConfig, MemoryLayout},
};
use serde_json::json;

fn main() -> PipelineResult<()> {
    let layout = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..ETHEREUM_BLOCK_MEMORY
    })?;
    let guest = json!({
        "advice_start": layout.untrusted_advice_start,
        "advice_length": layout.max_untrusted_advice_size,
        "output_start": layout.output_start,
        "output_size": layout.output_end - layout.output_start,
        "stack_size": layout.stack_size,
        "heap_capacity": layout.heap_size,
        "ram_start": RAM_START_ADDRESS,
        "stack_canary_size": STACK_CANARY_SIZE,
    });
    serde_json::to_writer(std::io::stdout().lock(), &guest)?;
    Ok(())
}
