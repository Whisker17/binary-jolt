//! Host-only failure diagnostics for the byte-backed node preflight executor.

use binary_jolt_isa::SourceTraceRow;
use object::{File, Object, ObjectSymbol, SymbolKind};
use std::error::Error;

pub(super) struct GuestDiagnostics {
    handlers: Vec<(u64, String)>,
    arguments: [u64; 3],
    return_pc: u64,
}

impl GuestDiagnostics {
    pub(super) fn new(elf: &[u8]) -> Result<Option<Self>, Box<dyn Error>> {
        if std::env::var_os("JOLT_BACKTRACE").is_none() {
            return Ok(None);
        }
        let object = File::parse(elf)?;
        let handlers = object
            .symbols()
            .filter(|symbol| symbol.kind() == SymbolKind::Text)
            .filter_map(|symbol| {
                let name = symbol.name().ok()?;
                (name.contains("alloc_error")
                    || name.contains("rust_oom")
                    || matches!(name, "sys_panic" | "sys_write" | "census_abort"))
                .then(|| (symbol.address(), name.to_owned()))
            })
            .collect();
        Ok(Some(Self {
            handlers,
            arguments: [0; 3],
            return_pc: 0,
        }))
    }

    #[expect(
        clippy::print_stderr,
        reason = "opt-in CLI failure diagnostics must stay separate from JSON results"
    )]
    pub(super) fn observe(&mut self, row: SourceTraceRow) {
        for (address, name) in &self.handlers {
            if row.pc() == *address {
                eprintln!(
                    "guest failure handler {name} at {address:#x}: a0={}, a1={}, a2={}, return_pc={:#x}",
                    self.arguments[0], self.arguments[1], self.arguments[2], self.return_pc
                );
            }
        }
        if let Some(write) = row.registers().rd {
            if write.register == 1 {
                self.return_pc = write.post_value;
            }
            if let Some(index) = write.register.checked_sub(10) {
                if let Some(argument) = self.arguments.get_mut(usize::from(index)) {
                    *argument = write.post_value;
                }
            }
        }
    }
}
