use common::{
    constants::{RAM_START_ADDRESS, STACK_CANARY_SIZE},
    jolt_device::{MemoryConfig, MemoryLayout},
};
use object::{File, Object, ObjectSymbol, SymbolSection};
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

use super::StreamResult;

/// An ELF that declares a Jeth memory layout disagrees with the host configuration.
#[derive(Debug)]
pub struct BlockGuestLayoutError {
    pub symbol: &'static str,
    pub expected: u64,
    /// The symbol value, if the ELF defines the symbol as absolute.
    pub found: Option<u64>,
}

impl Display for BlockGuestLayoutError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "guest layout symbol {}: expected {:#x}",
            self.symbol, self.expected
        )?;
        match self.found {
            Some(found) => write!(f, ", found {found:#x}"),
            None => f.write_str(", missing absolute definition"),
        }
    }
}

impl Error for BlockGuestLayoutError {}

pub(super) fn check_guest_layout(elf: &[u8], memory: MemoryConfig) -> StreamResult<()> {
    let Ok(file) = File::parse(elf) else {
        return Ok(()); // Preprocessing reports malformed ELFs.
    };
    // The linker symbols specify I/O placement and capacities independent of image size.
    let layout = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..memory
    })?;
    let expected = [
        ("__jeth_advice_start", layout.untrusted_advice_start),
        ("__jeth_advice_length", layout.max_untrusted_advice_size),
        ("__jeth_output_start", layout.output_start),
        ("__jeth_output_size", layout.max_output_size),
        ("__jeth_stack_size", layout.stack_size),
        ("__jeth_heap_capacity", layout.heap_size),
        ("__jeth_ram_start", RAM_START_ADDRESS),
        ("__jeth_stack_canary_size", STACK_CANARY_SIZE),
    ];
    let mut definitions = [None; 8];
    let mut remaining = definitions.len();
    for symbol in file.symbols() {
        let Ok(name) = symbol.name() else {
            continue;
        };
        if !name.starts_with("__jeth_") {
            continue;
        }
        for (slot, &(target, _)) in definitions.iter_mut().zip(&expected) {
            if slot.is_none() && name == target {
                *slot =
                    Some((symbol.section() == SymbolSection::Absolute).then(|| symbol.address()));
                remaining -= 1;
                break;
            }
        }
        if remaining == 0 {
            break;
        }
    }
    if remaining == definitions.len() {
        return Ok(()); // Generic and archived ELFs lack these symbols.
    }
    for ((symbol, expected), definition) in expected.into_iter().zip(definitions) {
        let found = definition.flatten();
        if found != Some(expected) {
            return Err(BlockGuestLayoutError {
                symbol,
                expected,
                found,
            }
            .into());
        }
    }
    Ok(())
}
