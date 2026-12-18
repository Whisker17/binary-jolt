use binary_jolt_isa::{BinaryMultiply, PortCall};
use jolt_riscv::{SourceInstruction, SourceInstructionKind as Kind};

use super::{
    Bytecode, BytecodeError, BytecodeRow, Grid, LoweringError, LoweringInstruction, MemoryCall,
    INSTRUCTION_BYTES,
};
use crate::{Codec, PortCodec};
use crate::{Layout, PortFixture, Variant};

/// Placed bytecode for a host port fixture. Its configuration is outside the
/// registered key profile mask.
#[derive(Debug, Clone)]
pub struct PortBytecode {
    bytecode: Bytecode,
    fixture: PortFixture,
}

impl PortBytecode {
    pub fn preprocess(
        instructions: &[SourceInstruction],
        layout: &Layout,
        fixture: PortFixture,
    ) -> Result<Self, BytecodeError> {
        let layout = Self::layout(fixture, layout)?;
        let bytecode = Bytecode::preprocess(instructions, &layout)?;
        Ok(Self { bytecode, fixture })
    }

    pub fn preprocess_descriptors(
        instructions: &[LoweringInstruction],
        layout: &Layout,
        fixture: PortFixture,
    ) -> Result<Self, BytecodeError> {
        let layout = Self::layout(fixture, layout)?;
        let bytecode = Bytecode::preprocess_descriptors(instructions, &layout)?;
        Ok(Self { bytecode, fixture })
    }

    fn layout(fixture: PortFixture, layout: &Layout) -> Result<Layout, BytecodeError> {
        if fixture.configuration() != layout.configuration()
            || layout.log_K_ram() < fixture.min_log_ram()
        {
            return Err(LoweringError::PortFixtureLayout.into());
        }
        Ok(layout.clone())
    }

    pub fn with_continuations(mut self) -> Result<Self, BytecodeError> {
        self.bytecode = self.bytecode.with_continuations()?;
        if !self.bytecode.check_pad_predecessors() {
            return Err(BytecodeError::ContinuationOption);
        }
        Ok(self)
    }

    pub fn bytecode(&self) -> &Bytecode {
        &self.bytecode
    }

    pub fn rows(&self) -> &[BytecodeRow] {
        self.bytecode.rows()
    }

    pub fn decoded_rows(&self) -> &[BytecodeRow] {
        self.bytecode.decoded_rows()
    }

    pub fn family_opcode(&self, index: usize) -> Option<u8> {
        self.bytecode.family_opcode(index)
    }

    pub fn lowest_address(&self) -> u64 {
        self.bytecode.lowest_address()
    }

    pub fn log_K(&self) -> usize {
        self.bytecode.log_K()
    }

    pub fn pc_base(&self) -> u64 {
        self.bytecode.pc_base()
    }

    pub fn extent(&self) -> u64 {
        self.bytecode.extent()
    }

    /// The PC grid of the dense text table.
    pub fn grid(&self) -> &Grid {
        self.bytecode.grid()
    }

    pub fn fixture(&self) -> PortFixture {
        self.fixture
    }
    pub fn codec(&self) -> PortCodec {
        Codec::for_port_fixture(self.fixture, self.lowest_address(), self.pc_base())
    }
}

impl Bytecode {
    pub(super) fn check_port_source(instruction: &SourceInstruction) -> Result<(), LoweringError> {
        let source = instruction.row();
        let pc = source.address as u64;
        if source.is_compressed {
            return Err(LoweringError::CompressedSource { pc });
        }
        let invalid_key = match source.inline {
            Some(key) => {
                instruction.kind() != Kind::Inline
                    || (PortCall::from_key(key).is_none()
                        && BinaryMultiply::from_key(key).is_none())
            }
            None => instruction.kind() == Kind::Inline,
        };
        if invalid_key {
            return Err(LoweringError::InlineKey { pc });
        }
        Ok(())
    }
}

impl MemoryCall {
    pub(crate) const fn port_call(self) -> PortCall {
        match self {
            Self::Keccak(flavour) => PortCall::Keccak(flavour),
            Self::Bigint(flavour) => PortCall::Bigint(flavour),
        }
    }

    pub(super) fn lower_port_call(self, pc: u64) -> BytecodeRow {
        let (rs1, rs2, rd) = PortCall::ROW_OPERANDS;
        BytecodeRow {
            call: Some(self),
            variant: Some(Variant::ADVICE),
            pc,
            imm: u64::from(self.port_call().advice_code()),
            pc_plus_imm: pc,
            fall_through_pc: pc.wrapping_add(INSTRUCTION_BYTES),
            rs1,
            rs2,
            rd,
            ..BytecodeRow::default()
        }
    }
}
