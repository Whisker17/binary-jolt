use super::{chunk_index_in_horizon, ExecutionStatement, JoinError};
use crate::{
    admission::descriptor::RegistrationDescriptor,
    advice::{
        AdviceError, AdviceIdentity, AdvicePolicy, AdvisedExecutionError, CensusAdvice,
        CheckedAdvisedExecution,
    },
    commitment::BitsCommitmentScheme,
    continuation::Role,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    snapshot::SnapshotIdentity,
    statement::{CheckedInputs, Statement, TraceExponent},
};

/// Borrowed metadata only. Body decoding follows the successful complete census.
#[derive(Clone, Copy)]
pub(super) struct ChunkHeader<'s, 'a> {
    pub statement: &'s Statement,
    pub parameter_set: Option<u8>,
    pub log_T: TraceExponent,
    pub log_K_ram: u8,
    pub advice: Option<CensusAdvice<'a>>,
    pub genesis_body: bool,
}

pub(super) fn preconditions(
    execution: &ExecutionStatement,
    chunks: usize,
    certificates: usize,
) -> Result<(), JoinError> {
    let last = chunks.checked_sub(1).ok_or(JoinError::Shape)?;
    let index = u32::try_from(last).map_err(|_| JoinError::Shape)?;
    if !chunk_index_in_horizon(index, execution.n_max)
        || certificates != last
        || execution.statement.continuation.is_some()
    {
        return Err(JoinError::Shape);
    }
    Ok(())
}

pub(super) fn package_row<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    advised: bool,
    log_T: Option<TraceExponent>,
    n_max: u32,
    index: usize,
) -> Result<Option<RegistrationDescriptor>, JoinError> {
    let row = CheckedInputs::package_row(preprocessing, statement, advised, None, log_T)
        .map_err(|error| chunk_error(index, error))?;
    if let Some(row) = &row {
        row.validate_horizon(n_max)
            .map_err(|error| chunk_error(index, error))?;
    }
    Ok(row)
}

pub(super) fn check_advice_policy<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    policy: AdvicePolicy,
    present: bool,
) -> Result<(), JoinError> {
    policy
        .check(present)
        .map_err(|error| chunk_error(0, error))?;
    preprocessing
        .check_advice_profile(present)
        .map_err(|error| chunk_error(0, error))
}

/// Holds the first header and previous public endpoint, independent of the
/// directory length. Report parse, public-shape and policy failures before
/// comparing shared execution data or admitting any local plan.
pub(super) struct DirectoryCensus<'s, 'a> {
    execution: &'s ExecutionStatement,
    count: usize,
    first: ChunkHeader<'s, 'a>,
    previous: Option<(&'s Statement, u8)>,
    public: Result<(), JoinError>,
    admission: Result<(), JoinError>,
    shared: Result<(), JoinError>,
    seams: Result<(), JoinError>,
}

impl<'s, 'a> DirectoryCensus<'s, 'a> {
    pub(super) fn new<S: BitsCommitmentScheme>(
        preprocessing: &VerifierPreprocessing<S>,
        execution: &'s ExecutionStatement,
        count: usize,
        first: ChunkHeader<'s, 'a>,
        policy: AdvicePolicy,
    ) -> Self {
        Self::for_interval(
            preprocessing,
            execution,
            count,
            0,
            first.log_K_ram,
            first,
            policy,
        )
    }

    pub(super) fn for_interval<S: BitsCommitmentScheme>(
        preprocessing: &VerifierPreprocessing<S>,
        execution: &'s ExecutionStatement,
        count: usize,
        start: usize,
        genesis_log_ram: u8,
        first: ChunkHeader<'s, 'a>,
        policy: AdvicePolicy,
    ) -> Self {
        let present = first.advice.is_some();
        let admission = check_advice_policy(preprocessing, policy, present);
        Self {
            execution,
            count,
            first,
            previous: None,
            public: public_bounds(preprocessing, &execution.statement, genesis_log_ram),
            admission,
            shared: if start != 0
                || first.statement.continuation.as_ref().is_none_or(|block| {
                    block
                        .check_entry(preprocessing.program().metadata().entry_pc)
                        .is_ok()
                }) {
                Ok(())
            } else {
                Err(JoinError::Genesis)
            },
            seams: Ok(()),
        }
    }

    pub(super) fn scan<S: BitsCommitmentScheme>(
        &mut self,
        preprocessing: &VerifierPreprocessing<S>,
        index: usize,
        header: ChunkHeader<'s, '_>,
        row: Option<&RegistrationDescriptor>,
    ) {
        if self.public.is_ok() {
            self.public = self.check_public(preprocessing, index, &header);
        }
        if self.admission.is_ok() {
            self.admission = self.check_admission(preprocessing, index, &header, row);
        }
        if self.public.is_ok() && self.admission.is_ok() && self.shared.is_ok() {
            self.shared = self.check_shared(index, &header);
            if self.seams.is_ok() {
                if let Some((statement, log_K_ram)) = self.previous {
                    self.seams = Self::check_seam(index, statement, log_K_ram, &header);
                }
            }
        }
        self.previous = Some((header.statement, header.log_K_ram));
    }

    pub(super) fn finish(self) -> Result<(), JoinError> {
        self.public?;
        self.admission?;
        self.shared?;
        self.seams
    }

    fn check_public<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        index: usize,
        header: &ChunkHeader<'_, '_>,
    ) -> Result<(), JoinError> {
        public_bounds(preprocessing, header.statement, header.log_K_ram)?;
        let expected = if self.count == 1 {
            Role::Single
        } else if index == 0 {
            Role::First
        } else if index + 1 == self.count {
            Role::Last
        } else {
            Role::Middle
        };
        let block = header.statement.continuation.as_ref();
        if block.map_or(Role::Single, |block| block.role()) != expected
            || block.map_or(0, |block| block.index()) as usize != index
        {
            return Err(JoinError::Index { chunk: index });
        }
        if let Some(block) = block {
            let registers = preprocessing
                .program()
                .metadata()
                .profile
                .configuration()
                .register_count();
            block.check_shape(registers).map_err(|_| JoinError::Shape)?;
            block
                .check_cycles(header.log_T)
                .map_err(|_| JoinError::Shape)?;
        }
        Ok(())
    }

    fn check_admission<S: BitsCommitmentScheme>(
        &self,
        preprocessing: &VerifierPreprocessing<S>,
        index: usize,
        header: &ChunkHeader<'_, '_>,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<(), JoinError> {
        if header.advice.is_some() != self.first.advice.is_some() {
            return Err(chunk_error(index, AdviceError::Encoding));
        }
        if self.count > 1 {
            preprocessing
                .admit_continuation_with_registration(
                    header.log_T.get(),
                    header.log_K_ram,
                    self.execution.n_max,
                    row,
                )
                .map_err(|_| JoinError::UncertifiedProfile)?;
        }
        Ok(())
    }

    fn check_shared(&self, index: usize, header: &ChunkHeader<'_, '_>) -> Result<(), JoinError> {
        if header.log_T != self.first.log_T
            || header.statement.device != self.execution.statement.device
            || header.parameter_set != self.first.parameter_set
        {
            return Err(JoinError::SharedStatement { chunk: index });
        }
        if let (Some(binding), Some(reference)) = (header.advice, self.first.advice) {
            if header.genesis_body != (index == 0) {
                return Err(chunk_error(index, AdviceError::Encoding));
            }
            {
                binding
                    .identity
                    .check_region(header.statement)
                    .map_err(|error| chunk_error(index, error))?;
            }
            if binding.n_max != self.execution.n_max
                || binding.n_max != reference.n_max
                || binding.digest != reference.digest
                || binding.identity != reference.identity
            {
                return Err(chunk_error(index, AdviceError::Identity));
            }
        }
        Ok(())
    }

    fn check_seam(
        cut: usize,
        left: &Statement,
        left_log_K_ram: u8,
        right: &ChunkHeader<'_, '_>,
    ) -> Result<(), JoinError> {
        let before = left.continuation.as_ref().ok_or(JoinError::Seam { cut })?;
        check_boundary(
            cut,
            before.pc_out().ok_or(JoinError::Seam { cut })?,
            before.r_out().ok_or(JoinError::Seam { cut })?,
            before.snapshot_out().ok_or(JoinError::Seam { cut })?,
            left_log_K_ram,
            right.statement,
            right.log_K_ram,
        )
    }
}

fn public_bounds<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    log_K_ram: u8,
) -> Result<(), JoinError> {
    CheckedInputs::check_public_memory_bounds(preprocessing, statement, log_K_ram)
        .map_err(|_| JoinError::Shape)
}

pub(super) fn advised_execution<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    execution: &ExecutionStatement,
    single: bool,
    (log_T, log_K_ram): (TraceExponent, u8),
    parameter_set: u8,
    advice: Option<(AdviceIdentity, &[u8; 32])>,
    row: Option<&RegistrationDescriptor>,
) -> Result<Option<CheckedAdvisedExecution>, JoinError> {
    let Some((identity, digest)) = advice else {
        return Ok(None);
    };
    let row = row.ok_or(JoinError::UncertifiedProfile)?;
    let checked = CheckedInputs::of_advised_genesis_with_registration(
        preprocessing,
        &execution.statement,
        log_T,
        log_K_ram,
        row,
    )
    .map_err(|error| chunk_error(0, error))?;
    let common = if single {
        CheckedAdvisedExecution::new(
            &checked,
            row,
            execution.n_max,
            parameter_set,
            identity,
            false,
        )
    } else {
        CheckedAdvisedExecution::continuation_with_registration(
            &checked,
            row,
            execution.n_max,
            parameter_set,
            identity,
        )
    }
    .map_err(|error| chunk_error(0, error))?;
    if common.digest() != digest {
        return Err(chunk_error(0, AdvisedExecutionError::Binding));
    }
    Ok(Some(common))
}

pub(super) fn chunk_error(chunk: usize, source: impl Into<BinaryJoltVerifierError>) -> JoinError {
    JoinError::Chunk {
        chunk,
        source: Box::new(source.into()),
    }
}

pub(super) fn check_halt(expected: Option<u64>, actual: u64) -> Result<(), JoinError> {
    if let Some(expected) = expected {
        if expected != actual {
            return Err(JoinError::HaltPc { expected, actual });
        }
    }
    Ok(())
}

/// Shared by flat seams and a group's incoming predecessor witness.
pub(super) fn check_boundary(
    cut: usize,
    pc: u64,
    registers: &[u64],
    snapshot: &SnapshotIdentity,
    left_log_ram: u8,
    right: &Statement,
    right_log_ram: u8,
) -> Result<(), JoinError> {
    let after = right.continuation.as_ref().ok_or(JoinError::Seam { cut })?;
    if pc != after.pc_in()
        || Some(registers) != after.r_in()
        || Some(snapshot) != after.snapshot_in()
    {
        return Err(JoinError::Seam { cut });
    }
    if snapshot.n() > left_log_ram.min(right_log_ram) {
        return Err(JoinError::SnapshotSize { cut });
    }
    Ok(())
}
