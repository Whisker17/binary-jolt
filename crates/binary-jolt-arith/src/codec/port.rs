use binary_jolt_isa::PortCall;

use super::{Codec, CodecError};
use crate::{BitsRow, BytecodeRow, PortFixture, Stride, Variant, INSTRUCTION_BYTES};

/// Static encoder for the integration fixture. Its rows have no registered key identity.
#[derive(Clone, Copy, Debug)]
pub struct PortCodec {
    fixture: PortFixture,
    codec: Codec,
}

impl Codec {
    pub fn for_port_fixture(fixture: PortFixture, lowest_address: u64, pc_base: u64) -> PortCodec {
        PortCodec {
            fixture,
            codec: Self::for_configuration(fixture.configuration(), lowest_address, pc_base),
        }
    }
}

impl PortCodec {
    /// The lane codec [`Self::encode`] writes rows through; its configuration
    /// is the packed rows' selector layout.
    pub fn lanes(&self) -> Codec {
        self.codec
    }

    pub fn encode(&self, row: &BytecodeRow) -> Result<BitsRow, CodecError> {
        if let Some(call) = row.call {
            if row.variant != Some(Variant::ADVICE)
                || !call.kind().enabled(self.fixture.configuration())
                || u32::try_from(row.imm)
                    .ok()
                    .and_then(PortCall::from_advice_code)
                    != Some(call.port_call())
                || (row.rs1, row.rs2, row.rd) != PortCall::ROW_OPERANDS
                || !Stride::FULL.is_text_pc(row.pc)
                || row.fall_through_pc != row.pc.wrapping_add(INSTRUCTION_BYTES)
                || row.pc_plus_imm != row.pc
                || row.mode.is_some()
                || row.tag.is_some()
                || row.exit
            {
                return Err(CodecError::AdviceCode);
            }
        }
        // A value load's fused result `RdPreValue XOR Inc` comes from
        // the StraddleLoad record, so only the LOAD*_X0 variants may name x0 as rd.
        if row.rd == 0
            && row.variant.is_some_and(|variant| {
                matches!(
                    variant,
                    Variant::LH | Variant::LHU | Variant::LW | Variant::LWU | Variant::LD
                )
            })
        {
            return Err(CodecError::LoadX0Variant);
        }
        self.codec.encode(row)
    }
}
