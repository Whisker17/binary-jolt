#[cfg(feature = "scoped-eth")]
pub(crate) use super::fixture::replay_scoped_base;
use super::{advised_block_memory, check_guest_layout, genesis_statement};
#[cfg(feature = "scoped-eth")]
use super::{BlockProgram, ProgramRequest};
use crate::{
    scoped_eth::{PinError, Role},
    PipelineResult,
};
use binary_jolt_arith::Configuration;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::{admission::Admission, statement::Statement, whir::WhirBits};
use common::jolt_device::MemoryConfig;
use std::error::Error;

pub(crate) fn prepare_genesis(
    elf: &[u8],
    memory: MemoryConfig,
    configuration: Configuration,
    expected_output: Vec<u8>,
    admission: &Admission,
    key: &[u8],
) -> PipelineResult<Statement> {
    let memory = advised_block_memory(memory);
    check_guest_layout(elf, memory).map_err(|error| -> Box<dyn Error> { error })?;
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        elf,
        memory,
        DecodeMode::DataHoles,
        (),
        configuration.ap(),
        configuration,
        admission,
    )?;
    if preprocessing
        .key()
        .ok_or(PinError::Key(Role::Base))?
        .to_bytes()
        != key
    {
        return Err(PinError::Key(Role::Base).into());
    }
    let (_, memory, _) = admitted.into_parts();
    drop(preprocessing);
    genesis_statement(&memory, Vec::new(), expected_output)
        .map_err(|error| -> Box<dyn Error> { error })
}

#[cfg(feature = "scoped-eth")]
pub(super) fn admit_genesis(
    request: ProgramRequest<'_>,
    admission: &Admission,
    key: &[u8],
) -> PipelineResult<(BlockProgram, Statement)> {
    let program = BlockProgram::admit(
        request.program,
        request.memory,
        request.configuration,
        admission,
    )
    .map_err(|error| -> Box<dyn Error> { error })?;
    if program
        .preprocessing
        .key()
        .ok_or(PinError::Key(Role::Base))?
        .to_bytes()
        != key
    {
        return Err(PinError::Key(Role::Base).into());
    }
    let genesis = program
        .genesis(request.public_input, request.expected_output)
        .map_err(|error| -> Box<dyn Error> { error })?;
    Ok((program, genesis))
}
