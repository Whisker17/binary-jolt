use binary_jolt_arith::PortBytecode;
use binary_jolt_arith::{Bytecode, BytecodeRow, Configuration};
use {binary_jolt_isa::PortCall, tracer::instruction::Instruction};

use super::super::TranspileError;

#[derive(Clone, Copy)]
pub enum NativeBasePlan<'a> {
    Registered(&'a Bytecode),
    Fixture(&'a PortBytecode),
}

impl<'a> From<&'a Bytecode> for NativeBasePlan<'a> {
    fn from(bytecode: &'a Bytecode) -> Self {
        Self::Registered(bytecode)
    }
}

macro_rules! plan_accessors {
    ($($name:ident -> $ty:ty),* $(,)?) => {$(
        pub(in crate::transpile) fn $name(self) -> $ty {
            match self {
                Self::Registered(bytecode) => bytecode.$name(),
                Self::Fixture(bytecode) => bytecode.$name(),
            }
        }
    )*};
}

impl<'a> NativeBasePlan<'a> {
    /// Whether calls run as one port cycle: every Keccak or Xbigint key and
    /// every host port fixture.
    pub(in crate::transpile) fn is_fixture(self) -> bool {
        self.configuration().port_calls()
    }
    pub(in crate::transpile) fn bind_fixture(
        self,
        instructions: &[Instruction],
    ) -> Result<(), TranspileError> {
        if !self.is_fixture() {
            return Ok(());
        }
        let calls = instructions.iter().filter_map(|instruction| {
            let source = instruction.source_instruction();
            let call = PortCall::from_key(source.row().inline?)?;
            Some((instruction.address(), call))
        });
        let lowered = self
            .decoded_rows()
            .iter()
            .filter(|row| row.call.is_some())
            .map(|row| (row.pc, row.imm));
        if !calls
            .map(|(pc, call)| (pc, u64::from(call.advice_code())))
            .eq(lowered)
        {
            return Err(TranspileError::Identity);
        }
        Ok(())
    }

    pub(in crate::transpile) fn bind_fixture_sites(
        self,
        sites: &[(u64, u64)],
    ) -> Result<(), TranspileError> {
        if !self.is_fixture() {
            return Ok(());
        }
        let lowered = self
            .decoded_rows()
            .iter()
            .filter(|row| row.call.is_some())
            .map(|row| (row.pc, row.imm));
        if !sites.iter().copied().eq(lowered) {
            return Err(TranspileError::Identity);
        }
        Ok(())
    }

    pub(in crate::transpile) fn registered(self) -> Result<&'a Bytecode, TranspileError> {
        match self {
            Self::Registered(bytecode) => Ok(bytecode),
            Self::Fixture(_) => Err(TranspileError::TraceLog(
                "port fixture has no registered cut plan",
            )),
        }
    }

    pub(in crate::transpile) fn configuration(self) -> Configuration {
        match self {
            Self::Registered(bytecode) => bytecode.configuration(),
            Self::Fixture(bytecode) => bytecode.fixture().configuration(),
        }
    }

    plan_accessors!(
        decoded_rows -> &'a [BytecodeRow],
        pc_base -> u64,
        lowest_address -> u64,
    );

    pub(super) fn extension_index(self, pc: u64) -> Result<u32, TranspileError> {
        self.lowered_index(pc).ok_or(TranspileError::TraceLog(
            "invalid native base extension capture",
        ))
    }

    pub(super) fn port_index(self, pc: u64) -> Result<u32, TranspileError> {
        self.lowered_index(pc)
            .ok_or(TranspileError::TraceLog("invalid native fixture call site"))
    }

    fn lowered_index(self, pc: u64) -> Option<u32> {
        self.index_of_pc(pc).and_then(|i| u32::try_from(i).ok())
    }

    pub(in crate::transpile) fn index_of_pc(self, pc: u64) -> Option<usize> {
        match self {
            Self::Registered(bytecode) => bytecode.index_of_pc(pc),
            Self::Fixture(bytecode) => {
                // PortBytecode exposes the dense, four-byte text table and its base.
                let index = usize::try_from(bytecode.grid().index_of(pc)?).ok()?;
                let row = bytecode.rows().get(index)?;
                (row.pc == pc && row.variant.is_some()).then_some(index)
            }
        }
    }
}
