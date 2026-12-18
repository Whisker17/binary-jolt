//! The decoded program and its per-instruction columns share a session.
use crate::device::DeviceTable;
use binary_jolt_arith::Configuration;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use std::error::Error;

pub enum Registers {
    Narrow(DeviceTable<u16>),
    Wide {
        registers: DeviceTable<u32>,
        exits: DeviceTable<u8>,
    },
}

pub struct ProgramViews {
    pub configuration: Configuration,
    pub code: DeviceTable<u64>,
    pub columns: DeviceTable<u64>,
    pub faces: DeviceTable<u64>,
    pub words: DeviceTable<u64>,
    pub registers: Registers,
    pub variants: DeviceTable<u8>,
}

impl ProgramViews {
    pub fn static_bytes(&self) -> usize {
        let registers = match &self.registers {
            Registers::Narrow(registers) => registers.len() * size_of::<u16>(),
            Registers::Wide { registers, exits } => {
                registers.len() * size_of::<u32>() + exits.len()
            }
        };
        (self.code.len() + self.columns.len() + self.faces.len() + self.words.len())
            * size_of::<u64>()
            + registers
            + self.variants.len()
    }

    pub fn captures(&self) -> bool {
        self.configuration.zicclsm()
    }

    pub fn same_registers(&self, view: &Registers) -> bool {
        match (&self.registers, view) {
            (Registers::Narrow(a), Registers::Narrow(b)) => a.device() == b.device(),
            (
                Registers::Wide {
                    registers: a,
                    exits: x,
                },
                Registers::Wide {
                    registers: b,
                    exits: y,
                },
            ) => a.device() == b.device() && x.device() == y.device(),
            _ => false,
        }
    }
}

// keep: (b) RV64IM also uses wide registers but only Zicclsm captures crossings.
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
#[test]
fn capture_follows_zicclsm() -> Result<(), Box<dyn Error>> {
    use crate::device::{ProofContext, Shape};
    use binary_jolt_arith::Addon;

    let mut shape = Shape::new(8, 1, Vec::new());
    let words = shape.table(1, 0..=0)?;
    let registers = shape.table(1, 0..=0)?;
    let exits = shape.table(1, 0..=0)?;
    let ctx = ProofContext::unsubmitted(&shape)?;
    let words = ctx.reserve(words, 1)?;
    let exits = ctx.reserve(exits, 1)?;
    let mut program = ProgramViews {
        configuration: Configuration::RV64I.with(Addon::M),
        code: words.clone(),
        columns: words.clone(),
        faces: words.clone(),
        words,
        registers: Registers::Wide {
            registers: ctx.reserve(registers, 1)?,
            exits: exits.clone(),
        },
        variants: exits,
    };
    assert!(!program.captures());
    program.configuration = program.configuration.with(Addon::Zicclsm);
    assert!(program.captures());
    Ok(())
}
