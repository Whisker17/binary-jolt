//! Public ELF preparation for the census. The maintained guest uses a pinned committed key.

use crate::outer::{Input, Prepared, ProgramPayload};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::{preprocessing::VerifierPreprocessing, program::PublicProgram};

impl<'a> Input<'a> {
    pub fn prepare(&self) -> Result<Prepared<'a>, u64> {
        let elf = match self.program {
            ProgramPayload::Public(elf) => elf,
            ProgramPayload::Committed(key) => return self.prepare_committed(key),
        };
        Self::check_proof_kind(self.configuration, self.proof)?;
        let program =
            preprocess_with_configuration(elf, self.memory, DecodeMode::Strict, self.configuration)
                .map_err(|_| 50u64)?;
        let program = PublicProgram::new(&program.bytecode, program.image, program.entry_pc)
            .map_err(|_| 51u64)?;
        let admission = self.admission()?;
        self.prepare_header(
            VerifierPreprocessing::public(program, (), &admission)
                .with_descriptor(admission.selected_row().digest())
                .map_err(|_| 62u64)?,
        )
    }
}
