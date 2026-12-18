//! Check a chunk at one RAM exponent before building its witness or committing a snapshot.

use super::{
    advice::AdvisedChunks,
    budget::{candidates, exclusive_extent, ram_minimum, select_ram, ChunkCensus},
    caps::check_family_rows,
    check_execution_header,
    cut::CutRam,
    fit, ChunkAssembler, ChunkingError,
};
use crate::{
    commitment::BitsCommitmentProver,
    error::{BinaryJoltProverError, CapacityError},
    prover::ProverPreprocessing,
};
use binary_jolt_arith::TraceExponent;
use binary_jolt_kernels::{source::layout::TraceLayout, BinaryJoltKernelError};
use binary_jolt_verifier::{
    admission::descriptor::{DomainError, RegistrationDescriptor},
    advice::CheckedAdvisedExecution,
    continuation::{Continuation, Role},
    error::BinaryJoltVerifierError,
    snapshot::SnapshotIdentity,
    statement::{CheckedInputs, FamilyDescriptor, Statement},
};

pub(super) struct EdgeQuery<'c> {
    pub index: usize,
    pub terminal: bool,
    pub rows: usize,
    pub held: usize,
    pub pc_out: u64,
    pub access: u64,
    pub sizing: Option<&'c CutRam>,
    pub snapshot_out: Option<u8>,
    pub census: Option<&'c ChunkCensus>,
}

pub(super) struct EdgeContext<'a, 'b, S: BitsCommitmentProver> {
    pub preprocessing: &'a ProverPreprocessing<S>,
    pub statement: &'a Statement,
    pub log_T: TraceExponent,
    pub registration: Option<&'b RegistrationDescriptor>,
    pub snapshot_in: Option<u8>,
    pub memory_limit: Option<u64>,
    pub advice: Option<&'b AdvisedChunks>,
    pub parameter_set: u8,
}

pub(super) struct EdgeAdmission<'a, S: BitsCommitmentProver> {
    checked: CheckedInputs<'a, S>,
    families: FamilyDescriptor,
    continuation: Option<CheckedAdvisedExecution>,
}

pub(super) fn chunk_role(index: usize, terminal: bool) -> Role {
    match (index == 0, terminal) {
        (true, true) => Role::Single,
        (true, false) => Role::First,
        (false, true) => Role::Last,
        (false, false) => Role::Middle,
    }
}

/// Geometry and schedule checks need not be monotone in the RAM exponent.
pub(super) fn first_passing<T>(
    row: Option<&RegistrationDescriptor>,
    minimum: u8,
    mut admit: impl FnMut(u8) -> Result<T, ChunkingError>,
) -> Result<T, ChunkingError> {
    let Some(row) = row else {
        return admit(minimum);
    };
    let mut first = None;
    for x in candidates(row.fields().sizes.ram_bits, minimum) {
        match admit(x) {
            Ok(value) => return Ok(value),
            Err(error) if first.is_none() => first = Some(error),
            Err(_) => {}
        }
    }
    Err(first
        .unwrap_or_else(|| BinaryJoltVerifierError::from(DomainError::Dimension("RAM")).into()))
}

impl<'a, S: BitsCommitmentProver> ChunkAssembler<'a, S> {
    pub(super) fn preflight(
        &self,
        edge: EdgeQuery<'_>,
    ) -> Result<CheckedInputs<'a, S>, ChunkingError> {
        self.preflight_with_families(edge)
            .map(|(checked, _)| checked)
    }

    pub(super) fn preflight_with_families(
        &self,
        edge: EdgeQuery<'_>,
    ) -> Result<(CheckedInputs<'a, S>, FamilyDescriptor), ChunkingError> {
        if edge.index != self.index || (self.index != 0) != self.snapshot_in.is_some() {
            return Err(ChunkingError::Dimension);
        }
        let minimum = ram_minimum(
            self.configuration(),
            [
                self.public_words,
                exclusive_extent(self.initial_ram.last().map(|word| word.0)),
                edge.access,
            ],
            self.snapshot_in
                .iter()
                .map(SnapshotIdentity::n)
                .chain(edge.snapshot_out),
        )?;
        let pin = self.ram.pin(self.index);
        let selected = edge.sizing.and_then(|s| s.exponent);
        if matches!((pin, selected), (Some(x), Some(y)) if x != y) {
            return Err(ChunkingError::Dimension);
        }
        let admitted = if let Some(x) = pin.or(selected) {
            let chosen = select_ram(self.index, Some(x), minimum, edge.terminal)?;
            self.edge_context().admit_edge(&edge, chosen)?
        } else {
            first_passing(self.registration.as_ref(), minimum, |x| {
                self.edge_context().admit_edge(&edge, x)
            })?
        };
        if let Some(common) = admitted.continuation {
            self.select_advised_continuation(common)?;
        }
        Ok((admitted.checked, admitted.families))
    }

    pub(super) fn check_role(
        &self,
        role: Role,
        x: u8,
        census: &ChunkCensus,
        sizing: &CutRam,
    ) -> Result<(), ChunkingError> {
        let edge = EdgeQuery {
            index: usize::from(role.has_input()),
            terminal: !role.has_output(),
            rows: self.log_T.cycles(),
            held: 0,
            pc_out: self.entry_pc,
            access: 0,
            sizing: Some(sizing),
            snapshot_out: None,
            census: Some(census),
        };
        self.edge_context().admit_edge(&edge, x).map(drop)
    }

    pub(super) fn edge_context(&self) -> EdgeContext<'a, '_, S> {
        EdgeContext {
            preprocessing: self.preprocessing,
            statement: self.statement,
            log_T: self.log_T,
            registration: self.registration.as_ref(),
            snapshot_in: self.snapshot_in.as_ref().map(SnapshotIdentity::n),
            memory_limit: self.memory_limit,
            advice: self.advice.as_ref().map(|advice| advice.execution.as_ref()),
            parameter_set: S::transcript_parameter_set(self.parameters),
        }
    }
}

impl<'a, S: BitsCommitmentProver> EdgeContext<'a, '_, S> {
    pub(super) fn check_boundary(
        &self,
        index: usize,
        row: &RegistrationDescriptor,
        x: u8,
        snapshot_out: Option<u8>,
        outgoing: bool,
    ) -> Result<(), ChunkingError> {
        let caps = row.fields().statement_caps;
        if self
            .snapshot_in
            .into_iter()
            .chain(snapshot_out)
            .any(|n| n > caps.snapshot_bits_max)
        {
            return Err(ChunkingError::Dimension);
        }
        let horizon = self
            .advice
            .as_ref()
            .map_or(caps.chunk_count_max, |advice| advice.context().n_max());
        if index + usize::from(outgoing) >= horizon as usize {
            return Err(CapacityError::Horizon { chunks: horizon }.into());
        }
        self.preprocessing.verifier().check_continuation_edge(
            (self.log_T.get(), Some(x)),
            [self.snapshot_in, snapshot_out],
            None,
            horizon,
            Some(row),
        )?;
        Ok(())
    }

    pub(super) fn admit_edge(
        &self,
        edge: &EdgeQuery<'_>,
        x: u8,
    ) -> Result<EdgeAdmission<'a, S>, ChunkingError> {
        if edge
            .sizing
            .and_then(|s| s.ram_cap)
            .is_some_and(|cap| x > cap)
        {
            return Err(CapacityError::Resource("log_K_ram").into());
        }
        let role = chunk_role(edge.index, edge.terminal);
        let cycles = self.log_T.cycles();
        if edge.rows > cycles || (role.has_output() && edge.rows == 0) {
            return Err(ChunkingError::Dimension);
        }
        let row = self.registration;
        if role != Role::Single {
            let metadata = self.preprocessing.program().metadata();
            Continuation::check_admission(
                metadata.profile.configuration(),
                metadata.pad_index.is_some(),
                self.log_T.get(),
                x,
            )?;
            if role.has_output() && edge.rows < cycles && metadata.pad_index.is_none() {
                return Err(ChunkingError::UnsupportedExecution);
            }
            if let Some(row) = row {
                self.check_boundary(edge.index, row, x, edge.snapshot_out, role.has_output())?;
            }
        }
        let checked = check_execution_header(
            self.preprocessing,
            self.statement,
            self.log_T,
            x,
            edge.pc_out,
        )?;
        let declared = edge
            .sizing
            .and_then(|s| s.declared.as_ref())
            .map(ChunkCensus::from_profile);
        if declared
            .as_ref()
            .zip(edge.census)
            .is_some_and(|(shape, live)| !shape.covers(live))
        {
            return Err(CapacityError::Geometry { chunk: edge.index }.into());
        }
        let geometry = declared.as_ref().or(edge.census);
        let families = fit::checked_families(edge.index, role, row, &checked, geometry)?;
        if let Some(cap) = edge.sizing.and_then(|s| s.family_rows) {
            check_family_rows(families.placement().log_rows(), cap)?;
        }
        // A nonterminal build may overlap a full next buffer on either input path.
        let held = if role.has_output() {
            cycles.max(edge.held)
        } else {
            edge.held
        };
        fit::check_memory(
            edge.index,
            checked.layout(),
            cycles,
            held,
            role.has_output(),
            self.memory_limit.ok_or(ChunkingError::HostMemory)?,
        )?;
        if self.advice.is_some() {
            let _ = TraceLayout::new(checked.layout())
                .fields()
                .packed::<u64>()
                .map_err(BinaryJoltKernelError::from)
                .map_err(BinaryJoltProverError::from)?;
        }
        let continuation = if role.has_input() {
            None
        } else {
            self.check_genesis_at(x, edge.terminal)?
        };
        Ok(EdgeAdmission {
            checked,
            families,
            continuation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::Configuration;
    use binary_jolt_verifier::admission::descriptor::rows;
    use std::error::Error;

    // keep: (a) a missing floor and a refused geometry do not exclude larger RAM exponents
    #[test]
    fn ram_candidates_respect_holes_and_stop_at_first_fit() -> Result<(), Box<dyn Error>> {
        let mut fields = rows::fixture(Configuration::RV64I, 1)?.fields().clone();
        fields.sizes.ram_bits &= !(1 << 16);
        let row = RegistrationDescriptor::new(fields)?;
        let mut visited = Vec::new();
        let chosen = first_passing(Some(&row), 16, |x| {
            visited.push(x);
            (x >= 18).then_some(x).ok_or(ChunkingError::Dimension)
        })?;
        assert_eq!(visited, [17, 18]);
        assert_eq!(chosen, 18);
        Ok(())
    }
}
