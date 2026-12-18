use super::{encode_rows, program_digest, ProgramError, RAM_START_ADDRESS, WORD_BYTES};
use crate::commitment::StaticGeometry;
use binary_jolt_arith::{BitsRow, Bytecode, BytecodeRow, Configuration, PortBytecode};

/// Checked host inputs to the public bytecode encoder and static commitment fixture.
/// The registered program and key constructors accept their own metadata types.
pub struct PortProgram<'a> {
    bytecode: &'a PortBytecode,
    image: &'a [(u64, u64)],
    image_start: u64,
    geometry: StaticGeometry,
    program_digest: [u8; 32],
}

impl<'a> PortProgram<'a> {
    pub fn new(bytecode: &'a PortBytecode, image: &'a [(u64, u64)]) -> Result<Self, ProgramError> {
        let lowest = bytecode.lowest_address();
        image_bounds!(bytecode, image, image_start, words);
        let configuration = bytecode.fixture().configuration();
        let geometry = StaticGeometry::for_image_words(configuration, bytecode.log_K(), words)?;
        let program_digest = program_digest(bytecode, image, lowest);
        Ok(Self {
            bytecode,
            image,
            image_start,
            geometry,
            program_digest,
        })
    }

    pub fn encode_bytecode(&self, rows: &mut [BitsRow]) -> Result<(), ProgramError> {
        let codec = self.bytecode.codec();
        encode_rows!(self.bytecode, rows, codec);
        Ok(())
    }

    pub fn program_digest(&self) -> &[u8; 32] {
        &self.program_digest
    }

    pub fn geometry(&self) -> StaticGeometry {
        self.geometry
    }

    pub fn image(&self) -> &[(u64, u64)] {
        self.image
    }

    pub fn image_start(&self) -> u64 {
        self.image_start
    }
}

impl TextRows for PortBytecode {
    fn configuration(&self) -> Configuration {
        self.fixture().configuration()
    }

    fn decoded_rows(&self) -> &[BytecodeRow] {
        self.decoded_rows()
    }

    fn family_opcode(&self, index: usize) -> Option<u8> {
        self.family_opcode(index)
    }
}

pub(super) type ProgramText = dyn TextRows;

pub(super) trait TextRows {
    fn configuration(&self) -> Configuration;
    fn decoded_rows(&self) -> &[BytecodeRow];
    fn family_opcode(&self, index: usize) -> Option<u8>;
}

impl TextRows for Bytecode {
    fn configuration(&self) -> Configuration {
        self.configuration()
    }

    fn decoded_rows(&self) -> &[BytecodeRow] {
        self.decoded_rows()
    }

    fn family_opcode(&self, index: usize) -> Option<u8> {
        self.family_opcode(index)
    }
}
